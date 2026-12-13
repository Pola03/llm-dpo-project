"""DPO and supervised sequence objectives."""

import torch
import torch.nn.functional as F

from dpo_imdb.data import collate


def sequence_logp(model, batch):
    """Sum the causal log-probabilities of scored, nonpadding tokens."""
    ids, attention, response = batch
    mask = response[:, 1:] & attention[:, 1:]
    hidden = model.transformer(
        input_ids=ids, attention_mask=attention, use_cache=False
    ).last_hidden_state
    logits = model.get_output_embeddings()(hidden[:, :-1, :][mask])
    nll = F.cross_entropy(logits.float(), ids[:, 1:][mask], reduction="none")
    # Masked scatter retains the sequence dimension and avoids CUDA atomic summation.
    return nll.new_zeros(mask.shape).masked_scatter(mask, -nll).sum(dim=-1)


def response_example(row, key):
    return row["prompt_ids"] + row[key], len(row["prompt_ids"])


def score_pairs(ctx, model, rows, eos, limit):
    examples = [
        response_example(row, key) for key in ("chosen_ids", "rejected_ids") for row in rows
    ]
    return sequence_logp(model, collate(ctx, examples, eos, limit)).chunk(2)


def dpo_loss(policy_w, policy_l, ref_w, ref_l, beta):
    """Compare the policy and reference log-odds of the same pair in FP32."""
    margin = beta * ((policy_w.float() - ref_w.float()) - (policy_l.float() - ref_l.float()))
    return -F.logsigmoid(margin).mean(), margin


def reference_tensors(ctx, rows):
    return [
        torch.tensor([row[key] for row in rows], dtype=torch.float32, device=ctx.device)
        for key in ("ref_chosen_logp", "ref_rejected_logp")
    ]


def ties_half(margin):
    return (margin > 0).float() + 0.5 * (margin == 0).float()


def batch_objective(ctx, model, rows, method, beta, eos, limit):
    if method == "dpo":
        w, l = score_pairs(ctx, model, rows, eos, limit)
        rw, rl = reference_tensors(ctx, rows)
        loss, margin = dpo_loss(w, l, rw, rl, beta)
        return loss, {
            "raw_accuracy": ties_half(w - l).mean(),
            "relative_accuracy": ties_half(margin).mean(),
            "margin": margin.mean(),
        }
    examples = [
        (row["input_ids"], 1) if method == "initial_sft" else response_example(row, "chosen_ids")
        for row in rows
    ]
    return (
        -sequence_logp(model, collate(ctx, examples, eos, limit)).sum() / loss_units(rows, method),
        {},
    )


def loss_units(rows, method):
    if method == "dpo":
        return len(rows)
    if method == "initial_sft":
        return sum(len(row["input_ids"]) - 1 for row in rows)
    return sum(len(row["chosen_ids"]) for row in rows)


def token_counts(rows, method):
    if method == "initial_sft":
        return sum(len(row["input_ids"]) for row in rows), loss_units(rows, method)
    response = sum(
        len(row["chosen_ids"]) + (len(row["rejected_ids"]) if method == "dpo" else 0)
        for row in rows
    )
    prompts = sum(len(row["prompt_ids"]) for row in rows)
    return response + prompts * (2 if method == "dpo" else 1), response
