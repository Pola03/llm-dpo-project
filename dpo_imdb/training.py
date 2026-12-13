"""Model loading and shared optimizer loop."""

import math

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM

from dpo_imdb.data import tokenizer_from
from dpo_imdb.objective import batch_objective, loss_units, token_counts
from dpo_imdb.runtime import (
    autocast,
    chunks,
    clear_memory,
    digest,
    file_manifest,
    read_json,
    retry_oom,
    seed_everything,
    seed_for,
    write_json,
)


def load_lm(ctx, path=None, frozen=False):
    kwargs = (
        {"local_files_only": True}
        if path
        else {"revision": ctx.config["lm_revision"], "token": False}
    )
    model = AutoModelForCausalLM.from_pretrained(
        path or ctx.config["lm"],
        use_safetensors=True,
        attn_implementation=ctx.config["attention"],
        **kwargs,
    )
    model = model.to(device=ctx.device, dtype=torch.float32)
    assert model.config.model_type == "gpt2"
    model.config.pad_token_id = model.config.eos_token_id
    model.generation_config.pad_token_id = model.config.eos_token_id
    if frozen:
        model.requires_grad_(False).eval()
    return model


def train_params(ctx, method):
    prefix = "sft" if method == "initial_sft" else "pref"
    return {
        key: ctx.config[f"{prefix}_{key}"]
        for key in ("epochs", "lr", "micro", "accum", "max_length")
    }


def update_learning_rate(step, total_steps, warmup_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return (total_steps - step) / max(1, total_steps - warmup_steps + int(warmup_steps > 0))


class AmpTrainingError(FloatingPointError):
    """A numerical failure during AMP training that can be retried in FP32."""


def new_optimizer(ctx, model, lr, total_steps, amp=True):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=ctx.config["weight_decay"], foreach=False
    )
    warmup_steps = min(total_steps, math.ceil(ctx.config["warmup_fraction"] * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: update_learning_rate(step, total_steps, warmup_steps)
    )
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=ctx.config["amp_init_scale"], enabled=amp and ctx.device.type == "cuda"
    )
    return optimizer, scheduler, scaler, warmup_steps


def optimizer_update(ctx, model, group, objective, units, micro, optimizer, scheduler, scaler):
    denominator = units(group)
    amp = scaler.is_enabled()
    # Replay the same dropout masks if a scaled backward pass overflows.
    cpu_rng = torch.get_rng_state() if amp else None
    cuda_rng = torch.cuda.get_rng_state(ctx.device) if amp and ctx.device.type == "cuda" else None
    optimizer.zero_grad(set_to_none=True)
    for retries in range(ctx.config["amp_max_retries"] + 1):
        if retries:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, ctx.device)
        group_loss = 0.0
        for batch in chunks(group, micro):
            with autocast(ctx, amp):
                loss, _ = objective(batch)
            weight = units(batch) / denominator
            scalar = float(loss.detach())
            if not math.isfinite(scalar):
                error = AmpTrainingError if amp else FloatingPointError
                raise error("Nonfinite training loss.")
            group_loss += scalar * weight
            scaler.scale(loss * weight).backward()
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), ctx.config["clip_norm"]))
        if math.isfinite(norm):
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            return group_loss, norm, retries

        optimizer.zero_grad(set_to_none=True)
        if not amp:
            raise FloatingPointError("Nonfinite gradient norm with AMP disabled.")
        scale = scaler.get_scale()
        if retries == ctx.config["amp_max_retries"]:
            raise AmpTrainingError(
                f"Nonfinite gradient norm at AMP scale {scale:g} after {retries} retries of the same optimizer batch."
            )
        next_scale = scale * scaler.get_backoff_factor()
        # Explicit backoff also handles norm overflow when individual gradients are finite.
        scaler.update(new_scale=next_scale)
        print(
            f"AMP gradient overflow at scale {scale:g}. Retrying the same optimizer batch at scale {next_scale:g}."
        )


@torch.inference_mode()
def validate_training(ctx, model, rows, method, beta, eos, limit, micro, amp):
    model.eval()
    if not rows:
        return {"validation_loss": None}
    totals = {"loss": 0.0}
    denominator = loss_units(rows, method)
    for batch in chunks(rows, micro):
        with autocast(ctx, amp):
            loss, metrics = batch_objective(ctx, model, batch, method, beta, eos, limit)
        weight = loss_units(batch, method) / denominator
        for key, value in {"loss": loss, **metrics}.items():
            value = float(value)
            if not math.isfinite(value):
                error = AmpTrainingError if amp else FloatingPointError
                raise error(f"Nonfinite validation metric: {key}.")
            totals[key] = totals.get(key, 0.0) + value * weight
    return {f"validation_{key}": value for key, value in totals.items()}


def run_training(
    ctx, work, method, beta, train, validation, start_path, start_id, pair_set_id=None
):
    settings = train_params(ctx, method)
    effective = settings["micro"] * settings["accum"]
    total_steps = math.ceil(len(train) / effective) * settings["epochs"]
    assert total_steps > 0

    def attempt(micro, amp):
        seed_everything(ctx, ctx.config["seed"])
        model = load_lm(ctx, start_path)
        tokenizer = tokenizer_from(ctx, start_path)
        eos, limit = tokenizer.eos_token_id, settings["max_length"]
        optimizer, scheduler, scaler, warmup = new_optimizer(
            ctx, model, settings["lr"], total_steps, amp=amp
        )
        order_seed = seed_for(
            ctx, "epoch-order", "sft" if method == "initial_sft" else "preference"
        )
        rng = np.random.default_rng(order_seed)
        history, order_hashes = [], []
        updates, overflow_retries, seen_tokens, seen_response = 0, 0, 0, 0
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            order = rng.permutation(len(train)).tolist()
            order_hashes.append(digest(order))
            examples = [train[index] for index in order]
            train_sum = 0.0
            epoch_updates, epoch_retries, max_finite_norm = 0, 0, 0.0
            for group in tqdm(
                chunks(examples, effective),
                total=math.ceil(len(train) / effective),
                desc=f"{method} {beta or ''} epoch {epoch}",
                leave=False,
            ):
                loss, norm, retries = optimizer_update(
                    ctx,
                    model,
                    group,
                    lambda rows: batch_objective(ctx, model, rows, method, beta, eos, limit),
                    lambda rows: loss_units(rows, method),
                    micro,
                    optimizer,
                    scheduler,
                    scaler,
                )
                train_sum += loss * loss_units(group, method)
                max_finite_norm = max(max_finite_norm, norm)
                epoch_updates += 1
                epoch_retries += retries
                tokens, response = token_counts(group, method)
                seen_tokens += tokens * (1 + retries)
                seen_response += response * (1 + retries)
            updates += epoch_updates
            overflow_retries += epoch_retries
            row = dict(
                epoch=epoch,
                train_loss=train_sum / loss_units(train, method),
                optimizer_updates=epoch_updates,
                amp_overflow_retries=epoch_retries,
                max_finite_grad_norm=max_finite_norm,
                lr_after_epoch=scheduler.get_last_lr()[0],
                **validate_training(ctx, model, validation, method, beta, eos, limit, micro, amp),
            )
            if method == "initial_sft":
                for split in ("train", "validation"):
                    nll = row[f"{split}_loss"]
                    row[f"{split}_nll"] = nll
                    row[f"{split}_perplexity"] = math.exp(nll)
            history.append(row)
            print(row)
        if updates != total_steps:
            raise RuntimeError(
                f"Completed {updates} of {total_steps} scheduled updates for {method} {beta}."
            )
        scaler_final_scale = scaler.get_scale()
        del optimizer, scheduler, scaler
        model.save_pretrained(work, safe_serialization=True)
        tokenizer.save_pretrained(work)
        checkpoint_id = digest(file_manifest(work))
        pd.DataFrame(history).to_csv(work / "training.csv", index=False)
        return dict(
            checkpoint_id=checkpoint_id,
            starting_checkpoint_id=start_id,
            pair_set_id=pair_set_id,
            method=method,
            beta=beta,
            seed=ctx.config["seed"],
            optimizer="AdamW",
            weight_decay=ctx.config["weight_decay"],
            clip_norm=ctx.config["clip_norm"],
            epochs=settings["epochs"],
            lr=settings["lr"],
            max_length=limit,
            effective_batch=effective,
            microbatch=micro,
            nominal_accumulation=math.ceil(effective / micro),
            epoch_order_seed=order_seed,
            epoch_order_ids=order_hashes,
            training_set_size=len(train),
            validation_set_size=len(validation),
            planned_updates=total_steps,
            optimizer_updates=updates,
            training_precision="cuda-float16 AMP" if amp else "float32",
            amp_overflow_retries=overflow_retries,
            amp_initial_scale=ctx.config["amp_init_scale"] if amp else None,
            amp_final_scale=scaler_final_scale,
            warmup_steps=warmup,
            nonfinite_loss_batches=0,
            tokens_processed=seen_tokens,
            response_tokens_processed=seen_response,
            loss_normalization="pair-mean" if method == "dpo" else "scored-token-mean",
        )

    attempts = []
    use_amp = ctx.device.type == "cuda"
    try:
        details, _ = retry_oom(
            ctx, lambda micro: attempt(micro, use_amp), settings["micro"], attempts
        )
    except AmpTrainingError as error:
        failure = str(error)
    else:
        failure = None
    if failure is not None:
        print(
            f"AMP failed for {method} ({failure}). Restarting from the original checkpoint in FP32."
        )
        clear_memory(ctx)
        details, _ = retry_oom(
            ctx, lambda micro: attempt(micro, False), attempts[-1]["batch_size"], attempts
        )
        details["amp_fallback_reason"] = failure
    details["attempts"] = attempts
    write_json(work / "run.json", details)
    return details


def check_checkpoint(path, metadata):
    files = {
        name: checksum
        for name, checksum in metadata["files"].items()
        if name not in {"run.json", "training.csv"}
    }
    assert {"model.safetensors", "config.json", "tokenizer.json"} <= files.keys()
    assert metadata["details"] == read_json(path / "run.json")
    assert metadata["details"]["checkpoint_id"] == digest(files)
    assert metadata["details"]["optimizer_updates"] == metadata["details"]["planned_updates"]
