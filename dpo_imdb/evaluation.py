"""Numerical checks, held-out metrics and paired confidence intervals."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GenerationConfig

from dpo_imdb.data import collate, index_by, left_pad, sft_tokens
from dpo_imdb.objective import (
    batch_objective,
    dpo_loss,
    reference_tensors,
    score_pairs,
    sequence_logp,
)
from dpo_imdb.preferences import (
    REFERENCE_SCORE_PROTOCOL,
    check_rewards,
    extract_continuations,
    generate_call,
    generation_config,
    positive_class,
)
from dpo_imdb.runtime import autocast, file_manifest, seed_everything, write_json
from dpo_imdb.training import load_lm, new_optimizer, optimizer_update


@torch.inference_mode()
def check_untruncated_generation(ctx, model, prompts, eos, config):
    assert (
        config.temperature == config.top_p == config.repetition_penalty == 1.0 and config.top_k == 0
    )
    assert config.min_length == config.min_new_tokens == config.no_repeat_ngram_size == 0
    assert all(
        getattr(config, key) is None
        for key in (
            "forced_bos_token_id",
            "forced_eos_token_id",
            "bad_words_ids",
            "suppress_tokens",
            "begin_suppress_tokens",
            "sequence_bias",
            "min_p",
        )
    )
    probe = GenerationConfig.from_dict(
        {**config.to_dict(), "max_new_tokens": min(config.max_new_tokens, 4)}
    )
    model.eval()
    ids, attention = left_pad(ctx, prompts, eos)
    sampled = generate_call(
        model,
        ids,
        attention,
        probe,
        return_dict_in_generate=True,
        output_logits=True,
        output_scores=True,
    )
    responses = extract_continuations(sampled.sequences, attention, eos, probe.max_new_tokens)
    assert len(sampled.logits) == len(sampled.scores) >= 1
    for raw, processed in zip(sampled.logits, sampled.scores):
        torch.testing.assert_close(raw, processed, rtol=0, atol=0)
    logps = [raw.float().log_softmax(dim=-1) for raw in sampled.logits]
    from_sampling = torch.stack(
        [
            sum(logps[t][i, token] for t, token in enumerate(response))
            for i, response in enumerate(responses)
        ]
    )
    batch = collate(
        ctx,
        [(x + y, len(x)) for x, y in zip(prompts, responses)],
        eos,
        ctx.config["pref_max_length"],
    )
    from_scoring = sequence_logp(model, batch)
    lengths = torch.tensor([len(row) for row in responses], device=ctx.device)
    error = ((from_sampling - from_scoring).abs() / lengths).max().item()
    assert error <= ctx.config["fp32_score_atol_per_token"], error
    return error


def model_preflight(
    ctx, work, reference_path, reference_meta, rows, development_prompts, eval_config, beta=0.5
):
    seed_everything(ctx, ctx.config["seed"])
    model = load_lm(ctx, reference_path).eval()
    eos, limit = model.config.eos_token_id, ctx.config["pref_max_length"]
    probe = rows[: min(4, ctx.config["pref_micro"] * ctx.config["pref_accum"])]
    with torch.inference_mode(), torch.autocast(ctx.device.type, enabled=False):
        w, l = score_pairs(ctx, model, probe, eos, limit)
        rw, rl = reference_tensors(ctx, probe)
        loss, _ = dpo_loss(w, l, rw, rl, beta)
        lengths = [
            torch.tensor([row[f"{kind}_length"] for row in probe], device=ctx.device)
            for kind in ("chosen", "rejected")
        ]
        errors = [
            (current - cached).abs() / length
            for current, cached, length in zip((w, l), (rw, rl), lengths)
        ]
        score_error = max(float(error.max()) for error in errors)
    initial_loss = float(loss)
    assert (
        score_error <= ctx.config["fp32_score_atol_per_token"]
    ), f"FP32 max logp error per token: {score_error:.6g}"
    assert (
        abs(initial_loss - math.log(2)) <= ctx.config["initial_dpo_loss_atol"]
    ), f"FP32 initial DPO loss: {initial_loss:.6g}"

    # Report the numerical effect of AMP separately from the FP32 checkpoint check.
    amp_diagnostics = {}
    if ctx.device.type == "cuda":
        with torch.inference_mode(), autocast(ctx, True):
            amp_w, amp_l = score_pairs(ctx, model, probe, eos, limit)
            amp_loss, _ = dpo_loss(amp_w, amp_l, rw, rl, beta)
        amp_error = max(
            float(((current - cached).abs() / length).max())
            for current, cached, length in zip((amp_w, amp_l), (rw, rl), lengths)
        )
        amp_finite = math.isfinite(float(amp_loss)) and math.isfinite(amp_error)
        amp_diagnostics = dict(
            initial_amp_dpo_loss=float(amp_loss) if amp_finite else None,
            max_amp_score_error_per_token=amp_error if amp_finite else None,
            amp_diagnostic_finite=amp_finite,
            amp_error_exceeds_diagnostic_tolerance=(
                amp_error > ctx.config["initial_score_atol_per_token"] if amp_finite else None
            ),
        )
    prompts = [development_prompts[0]["prompt_ids"][:-1], development_prompts[1]["prompt_ids"]]
    generation_error = check_untruncated_generation(ctx, model, prompts, eos, eval_config)

    model.train()
    parameter = model.transformer.h[0].ln_1.weight
    before = parameter.detach().clone()
    optimizer, scheduler, scaler, _ = new_optimizer(ctx, model, ctx.config["pref_lr"], 1, amp=False)
    step_loss, norm, _ = optimizer_update(
        ctx,
        model,
        probe,
        lambda batch: batch_objective(ctx, model, batch, "dpo", beta, eos, limit),
        len,
        min(ctx.config["pref_micro"], len(probe)),
        optimizer,
        scheduler,
        scaler,
    )
    assert math.isfinite(step_loss) and math.isfinite(norm) and norm > 0
    assert not torch.equal(
        before, parameter.detach()
    ), "Diagnostic policy update changed no checked weights."
    assert file_manifest(reference_path) == reference_meta["files"], "Reference checkpoint changed."
    results = dict(
        initial_dpo_loss=initial_loss,
        max_score_error_per_token=score_error,
        reference_score_protocol=REFERENCE_SCORE_PROTOCOL,
        generation_logp_error_per_token=generation_error,
        diagnostic_gradient_norm=norm,
        diagnostic_update_precision="float32",
        reference_unchanged=True,
        **amp_diagnostics,
    )
    write_json(work / "sanity.json", results)
    print(results)
    return results


def cpu_sanity(ctx):
    previous_threads = torch.get_num_threads()
    ctx = replace(ctx, device=torch.device("cpu"))
    torch.set_num_threads(1)
    try:
        seed_everything(ctx, ctx.config["seed"])
        w = torch.tensor([-3.0, -2.0], requires_grad=True)
        l = torch.tensor([-4.0, -3.0], requires_grad=True)
        loss, margin = dpo_loss(w, l, w.detach(), l.detach(), 0.1)
        torch.testing.assert_close(loss, torch.tensor(math.log(2)))
        assert torch.equal(margin, torch.zeros_like(margin))
        assert dpo_loss(w + 2, l, w.detach(), l.detach(), 0.1)[0] < loss
        assert dpo_loss(w - 2, l, w.detach(), l.detach(), 0.1)[0] > loss
        loss.backward()
        assert torch.isfinite(w.grad).all() and (w.grad < 0).all()
        assert torch.isfinite(l.grad).all() and (l.grad > 0).all()

        eos = 0
        config = GPT2Config(
            vocab_size=19,
            n_positions=16,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=1,
            eos_token_id=eos,
            pad_token_id=eos,
            resid_pdrop=0.0,
            embd_pdrop=0.0,
            attn_pdrop=0.0,
        )
        reference = GPT2LMHeadModel(config).requires_grad_(False).eval()
        examples = [([1, 2, 3, 0], 2), ([4, 5, 0], 2), ([6, 8, 9, 10, 11], 1)]
        batch = collate(ctx, examples, eos, 16)
        ids, attention, response = batch
        assert ids[1].tolist() == [4, 5, eos, eos, eos]
        assert response[1].tolist() == [False, False, True, False, False]
        assert attention[1].tolist() == [True, True, True, False, False]
        with torch.inference_mode():
            actual = sequence_logp(reference, batch)
            hf_ce = reference(
                input_ids=ids,
                attention_mask=attention,
                labels=ids.masked_fill(~response, -100),
                use_cache=False,
            ).loss
            torch.testing.assert_close(-actual.sum(), hf_ce * response.sum())

        left, att = left_pad(ctx, [[1, 2], [4]], eos)
        generated = torch.cat([left, torch.tensor([[3, eos, eos], [7, 8, 9]])], dim=1)
        assert extract_continuations(generated, att, eos, 3) == [[3, eos], [7, 8, 9]]
        assert sft_tokens([1, 2, 3], 4, eos) == [1, 2, 3, eos]
        assert sft_tokens([1, 2, 3, 4, 5], 4, eos) == [1, 2, 3, 4]
        assert positive_class({0: "PoSiTiVe", 1: "NEGATIVE"}) == 0
        check_rewards([0.0, 0.5, 1.0])
        check_untruncated_generation(
            ctx, reference, [[1, 2], [4]], eos, generation_config(eos, 1.0, 1.0, 3)
        )
    finally:
        torch.set_num_threads(previous_threads)
    print(
        "CPU sanity passed: DPO, gradients, EOS and masks, HF CE parity, sampling and label mapping."
    )


# Held-out metrics and bootstrap


GEN_METRICS = (
    "primary_reward",
    "secondary_reward",
    "primary_positive",
    "secondary_positive",
    "kl_nats",
    "logratio_per_token",
    "completion_length",
    "early_eos",
)


PREF_METRICS = ("raw_accuracy", "relative_accuracy")


def accuracy_credit(value):
    return 1.0 if value > 0 else 0.5 if value == 0 else 0.0


def raw_metrics(generations, pair_scores):
    generation_rows = []
    for row in generations:
        primary, secondary = row["primary_reward"], row["secondary_reward"]
        check_rewards([primary, secondary])
        kl = row["policy_logp"] - row["reference_logp"]
        generation_rows.append(
            {
                **row,
                "primary_positive": primary > 0.5,
                "secondary_positive": secondary > 0.5,
                "kl_nats": kl,
                "logratio_per_token": kl / row["completion_length"],
            }
        )
    reference = index_by(pair_scores["reference"], "pair_id")
    preference_rows = []
    for run_id, rows in pair_scores.items():
        assert set(index_by(rows, "pair_id")) == set(reference)
        for row in rows:
            ref = reference[row["pair_id"]]
            assert ref["token_id"] == row["token_id"]
            w, l = row["policy_chosen_logp"], row["policy_rejected_logp"]
            rw, rl = ref["policy_chosen_logp"], ref["policy_rejected_logp"]
            raw, relative = w - l, (w - rw) - (l - rl)
            preference_rows.append(
                dict(
                    run_id=run_id,
                    **row,
                    ref_chosen_logp=rw,
                    ref_rejected_logp=rl,
                    raw_margin=raw,
                    relative_margin=relative,
                    raw_accuracy=accuracy_credit(raw),
                    relative_accuracy=accuracy_credit(relative),
                )
            )
    return generation_rows, preference_rows


def bootstrap_draws(ctx, count):
    if count < 2:
        return None
    rng = np.random.default_rng(ctx.config["bootstrap_seed"])
    return rng.integers(0, count, size=(ctx.config["bootstrap_replicates"], count))


def bootstrap_summary(prompt_values, draws):
    result = {}
    for metric in prompt_values.columns:
        values = prompt_values[metric].to_numpy(dtype=np.float64)
        result[metric] = float(values.mean()) if len(values) else None
        lo, hi = (
            np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()
            if draws is not None
            else (None, None)
        )
        result.update({f"{metric}_ci_low": lo, f"{metric}_ci_high": hi})
    return result


def per_prompt(rows, metrics):
    if not rows:
        return pd.DataFrame(columns=metrics, dtype=float)
    return pd.DataFrame(rows).groupby("source_review_id", sort=True)[list(metrics)].mean()


def display_name(run_id, spec):
    return {"reference": "Reference (initial SFT)", "preferred_ft": "Preferred-FT"}.get(
        run_id
    ) or f"DPO β={spec['beta']:g}"


def summary_tables(ctx, runs, generations, preference_rows, test_pairs):
    summary, differences = [], []
    prompts = {
        run_id: per_prompt([row for row in generations if row["run_id"] == run_id], GEN_METRICS)
        for run_id in runs
    }
    prompt_index = prompts["reference"].index
    generation_draws = bootstrap_draws(ctx, len(prompt_index))
    pair_draws = bootstrap_draws(ctx, len(test_pairs))
    for run_id, spec in runs.items():
        metrics = prompts[run_id]
        assert metrics.index.equals(prompt_index)
        preferences = per_prompt(
            [row for row in preference_rows if row["run_id"] == run_id], PREF_METRICS
        )
        assert len(preferences) == len(test_pairs)
        meta = spec["meta"]
        details = meta["details"]
        profile = meta["profile"]
        summary.append(
            dict(
                run_id=run_id,
                label=display_name(run_id, spec),
                method=spec["method"],
                beta=spec["beta"],
                seed=details["seed"],
                mode=ctx.mode,
                training_phase=details["method"],
                training_set_size=details["training_set_size"],
                training_precision=details.get("training_precision", "cuda-float16 AMP"),
                optimizer_updates=details["optimizer_updates"],
                planned_updates=details["planned_updates"],
                preference_optimizer_updates=(
                    0 if run_id == "reference" else details["optimizer_updates"]
                ),
                amp_overflow_retries=details["amp_overflow_retries"],
                training_microbatch=details["microbatch"],
                effective_batch=details["effective_batch"],
                tokens_processed=details["tokens_processed"],
                response_tokens_processed=details["response_tokens_processed"],
                training_seconds=profile["seconds"],
                peak_allocated_mib=profile["peak_allocated_mib"],
                peak_reserved_mib=profile["peak_reserved_mib"],
                test_prompts=len(metrics),
                test_samples=sum(row["run_id"] == run_id for row in generations),
                test_pairs=len(test_pairs),
                **bootstrap_summary(metrics, generation_draws),
                **bootstrap_summary(preferences, pair_draws),
            )
        )
        if spec["method"] == "dpo":
            keys = ["primary_reward", "secondary_reward", "kl_nats"]
            delta = metrics[keys] - prompts["preferred_ft"][keys]
            differences.append(
                dict(
                    run_id=run_id,
                    baseline="preferred_ft",
                    prompts=len(delta),
                    **bootstrap_summary(delta, generation_draws),
                )
            )
    return summary, differences
