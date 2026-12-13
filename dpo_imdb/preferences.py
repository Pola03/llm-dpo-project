"""Sample continuations, label preferences and score frozen models."""

import inspect
import math
from itertools import combinations

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, GenerationConfig

from dpo_imdb.data import collate, decode, index_by, join_on, left_pad
from dpo_imdb.objective import response_example, score_pairs, sequence_logp
from dpo_imdb.runtime import (
    autocast,
    chunks,
    digest,
    retry_oom,
    seed_everything,
    write_json,
    write_rows,
)
from dpo_imdb.training import load_lm


REFERENCE_SCORE_PROTOCOL = {"version": 2, "forward_dtype": "float32", "logp_dtype": "float32"}


def positive_class(mapping):
    indices = [
        int(index)
        for index, label in mapping.items()
        if str(label).strip().casefold() == "positive"
    ]
    if len(indices) != 1 or len(mapping) != 2 or not 0 <= indices[0] < len(mapping):
        raise ValueError(
            f"Expected a binary sentiment classifier with one POSITIVE label: {mapping}"
        )
    return indices[0]


def check_rewards(probabilities):
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities):
        raise ValueError("Invalid sentiment probability.")


@torch.inference_mode()
def reward_batch(ctx, rows, name, batch_size):
    model_id, revision = ctx.config[name], ctx.config[f"{name}_revision"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, token=False)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, token=False, use_safetensors=name != "primary"
        )
        .to(ctx.device)
        .eval()
    )
    pos_id = positive_class(model.config.id2label)
    # RoBERTa starts position IDs at pad+1, leaving 512 usable positions of 514.
    max_length = model.config.max_position_embeddings
    if model.config.model_type == "roberta":
        max_length -= model.config.pad_token_id + 1
    max_length = min(max_length, tokenizer.model_max_length)
    print(model_id, model.config.id2label, "max input tokens:", max_length)
    results = []
    for batch in tqdm(
        chunks(rows, batch_size),
        total=math.ceil(len(rows) / batch_size),
        desc=f"Scoring {name}",
        leave=False,
    ):
        inputs = tokenizer(
            [row["text"] for row in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(ctx.device)
        logits = model(**inputs).logits
        probabilities = logits.float().softmax(-1)[:, pos_id].tolist()
        check_rewards(probabilities)
        results.extend(
            dict(sample_id=row["sample_id"], **{f"{name}_reward": prob})
            for row, prob in zip(batch, probabilities)
        )
    return results, dict(
        model=model_id,
        revision=revision,
        positive_class=pos_id,
        id2label={str(k): v for k, v in model.config.id2label.items()},
        max_length=max_length,
        dtype="float32",
    )


def make_pairs(rows, gap_threshold):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["source_review_id"], []).append(row)
    pairs, observed_gaps = [], []
    reasons = {"empty_or_duplicate": 0, "tie": 0, "below_threshold": 0}
    for source_id, candidates in grouped.items():
        ranked = sorted(candidates, key=lambda row: row["primary_reward"])
        eligible = [
            (" ".join(row["completion"].split()), row)
            for row in ranked
            if row["completion"].strip()
        ]
        distinct = [(lo, hi) for (a, lo), (b, hi) in combinations(eligible, 2) if a != b]
        if not distinct:
            reasons["empty_or_duplicate"] += 1
            continue
        rejected, chosen = max(
            distinct, key=lambda pair: pair[1]["primary_reward"] - pair[0]["primary_reward"]
        )
        gap = chosen["primary_reward"] - rejected["primary_reward"]
        observed_gaps.append(gap)
        if gap == 0 or gap < gap_threshold:
            reasons["tie" if gap == 0 else "below_threshold"] += 1
            continue
        assert chosen["generation_config_id"] == rejected["generation_config_id"]
        pairs.append(
            dict(
                pair_id=f"{chosen['split']}:{source_id}",
                split=chosen["split"],
                source_review_id=source_id,
                label=chosen["label"],
                prompt_ids=chosen["prompt_ids"],
                chosen_ids=chosen["completion_ids"],
                rejected_ids=rejected["completion_ids"],
                prompt=chosen["prompt"],
                chosen=chosen["completion"],
                rejected=rejected["completion"],
                chosen_reward=chosen["primary_reward"],
                rejected_reward=rejected["primary_reward"],
                reward_gap=gap,
                chosen_length=len(chosen["completion_ids"]),
                rejected_length=len(rejected["completion_ids"]),
                chosen_sample_id=chosen["sample_id"],
                rejected_sample_id=rejected["sample_id"],
                generation_config_id=chosen["generation_config_id"],
            )
        )

    def gap_stats(gaps):
        if not gaps:
            return None
        return dict(
            mean=float(np.mean(gaps)), median=float(np.median(gaps)), min=min(gaps), max=max(gaps)
        )

    return pairs, dict(
        prompts=len(grouped),
        candidates=len(rows),
        accepted=len(pairs),
        reasons=reasons,
        filtering_rate=1 - len(pairs) / len(grouped) if grouped else None,
        threshold=gap_threshold,
        observed_gap=gap_stats(observed_gaps),
        accepted_gap=gap_stats([row["reward_gap"] for row in pairs]),
    )


def check_pairs(ctx, pairs, prompts, threshold, eos):
    index_by(pairs, "pair_id")
    sources = index_by(prompts, "source_review_id")
    assert len({row["source_review_id"] for row in pairs}) == len(pairs)
    for row in pairs:
        source = sources[row["source_review_id"]]
        assert row["split"] == source["split"] and row["prompt_ids"] == source["prompt_ids"]
        assert row["pair_id"] == f"{row['split']}:{row['source_review_id']}"
        assert row["chosen_ids"] != row["rejected_ids"]
        assert " ".join(row["chosen"].split()) != " ".join(row["rejected"].split())
        check_rewards([row["chosen_reward"], row["rejected_reward"]])
        assert row["chosen_reward"] > row["rejected_reward"]
        assert row["reward_gap"] == row["chosen_reward"] - row["rejected_reward"] >= threshold
        for key in ("chosen", "rejected"):
            ids = row[f"{key}_ids"]
            assert row[key].strip() and len(ids) == row[f"{key}_length"] > 0
            assert len(ids) <= ctx.config["max_new_tokens"] and eos not in ids[:-1]
            assert len(row["prompt_ids"]) + len(ids) <= ctx.config["pref_max_length"]


def write_rewards(ctx, work, rows, name):
    (scores, details), attempts = retry_oom(
        ctx, lambda batch: reward_batch(ctx, rows, name, batch), ctx.config["classifier_batch"]
    )
    write_rows(work / "scores.jsonl", scores)
    details.update(attempts=attempts, rows=len(scores))
    write_json(work / "classifier.json", details)
    return details


def pair_token_id(row):
    return digest([row["prompt_ids"], row["chosen_ids"], row["rejected_ids"]])


@torch.inference_mode()
def reference_pair_scores(ctx, rows, reference_path, reference_id, batch_size):
    model = load_lm(ctx, reference_path, frozen=True)
    assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
    result = []
    with torch.autocast(ctx.device.type, enabled=False):
        for batch in chunks(rows, batch_size):
            w, l = score_pairs(
                ctx, model, batch, model.config.eos_token_id, ctx.config["pref_max_length"]
            )
            result.extend(
                dict(
                    pair_id=row["pair_id"],
                    token_id=pair_token_id(row),
                    reference_id=reference_id,
                    reference_forward_dtype=REFERENCE_SCORE_PROTOCOL["forward_dtype"],
                    ref_chosen_logp=chosen,
                    ref_rejected_logp=rejected,
                )
                for row, chosen, rejected in zip(batch, w.tolist(), l.tolist())
            )
    assert not any(p.grad is not None for p in model.parameters())
    return result


def check_cached_scores(rows, scores, reference_id):
    merged = join_on(rows, scores, "pair_id")
    for row in merged:
        assert row["reference_id"] == reference_id and row["token_id"] == pair_token_id(row)
        assert row.get("reference_forward_dtype") == REFERENCE_SCORE_PROTOCOL["forward_dtype"]
        assert all(
            math.isfinite(row[key]) and row[key] <= 0
            for key in ("ref_chosen_logp", "ref_rejected_logp")
        )
    return merged


# Sampling and scoring generated text


def generation_config(eos, temperature, top_p, horizon):
    return GenerationConfig(
        do_sample=True,
        num_beams=1,
        num_return_sequences=1,
        max_new_tokens=horizon,
        min_length=0,
        min_new_tokens=0,
        temperature=temperature,
        top_p=top_p,
        top_k=0,
        typical_p=1.0,
        min_p=None,
        epsilon_cutoff=0.0,
        eta_cutoff=0.0,
        repetition_penalty=1.0,
        no_repeat_ngram_size=0,
        bad_words_ids=None,
        suppress_tokens=None,
        begin_suppress_tokens=None,
        sequence_bias=None,
        forced_bos_token_id=None,
        forced_eos_token_id=None,
        renormalize_logits=False,
        eos_token_id=eos,
        pad_token_id=eos,
        use_cache=True,
    )


def generate_call(model, ids, attention, config, **kwargs):
    # Pinned Transformers supports this switch. Older versions accept a fully specified config by default.
    if "use_model_defaults" in inspect.signature(model.generate).parameters:
        kwargs["use_model_defaults"] = False
    return model.generate(
        input_ids=ids, attention_mask=attention, generation_config=config, **kwargs
    )


def truncate_at_eos(tokens, eos):
    return tokens[: tokens.index(eos) + 1] if eos in tokens else tokens


def extract_continuations(sequences, attention, eos, horizon):
    width = attention.shape[1]
    responses = [truncate_at_eos(row, eos) for row in sequences[:, width:].tolist()]
    assert all(
        1 <= len(ids) <= horizon and (len(ids) == horizon or ids[-1] == eos) for ids in responses
    )
    return responses


@torch.inference_mode()
def sample_rows(
    ctx, model, tokenizer, prompts, run_id, start_index, count, config, batch_size, seed, amp
):
    seed_everything(ctx, seed)
    model.eval()
    generation_id = digest(config.to_dict())
    samples = [
        (prompt, sample) for prompt in prompts for sample in range(start_index, start_index + count)
    ]
    result = []
    for batch in tqdm(
        chunks(samples, batch_size),
        total=math.ceil(len(samples) / batch_size),
        desc=f"Sampling {run_id}",
        leave=False,
    ):
        ids, attention = left_pad(
            ctx, [row["prompt_ids"] for row, _ in batch], tokenizer.eos_token_id
        )
        with autocast(ctx, amp):
            generated = generate_call(model, ids, attention, config)
        assert torch.equal(generated[:, : ids.shape[1]], ids)
        responses = extract_continuations(
            generated, attention, tokenizer.eos_token_id, config.max_new_tokens
        )
        for (row, sample), response in zip(batch, responses):
            source_id = row["source_review_id"]
            result.append(
                dict(
                    run_id=run_id,
                    sample_id=f"{run_id}:{source_id}:{sample}",
                    source_review_id=source_id,
                    split=row["split"],
                    label=row["label"],
                    sample_index=sample,
                    prompt_ids=row["prompt_ids"],
                    prompt=row["prompt"],
                    completion_ids=response,
                    completion=decode(tokenizer, response),
                    text=decode(tokenizer, row["prompt_ids"] + response),
                    completion_length=len(response),
                    ended_with_eos=response[-1] == tokenizer.eos_token_id,
                    early_eos=len(response) < config.max_new_tokens,
                    generation_config_id=generation_id,
                )
            )
    assert len({row["sample_id"] for row in result}) == len(samples)
    return result


@torch.inference_mode()
def score_generations(ctx, model, rows, eos, batch_size):
    scores = []
    for batch in chunks(rows, batch_size):
        examples = [response_example(row, "completion_ids") for row in batch]
        values = sequence_logp(
            model, collate(ctx, examples, eos, ctx.config["pref_max_length"])
        ).tolist()
        assert all(math.isfinite(value) and value <= 0 for value in values)
        scores.extend(values)
    return scores


def write_samples(
    ctx, work, model_path, tokenizer, prompts, run_id, start, count, config, seed, score_policy
):
    def attempt(batch_size):
        model = load_lm(ctx, model_path, frozen=True)
        rows = sample_rows(
            ctx,
            model,
            tokenizer,
            prompts,
            run_id,
            start,
            count,
            config,
            batch_size,
            seed,
            amp=not score_policy,
        )
        if score_policy:
            values = score_generations(ctx, model, rows, tokenizer.eos_token_id, batch_size)
            rows = [{**row, "policy_logp": value} for row, value in zip(rows, values)]
        return rows

    rows, attempts = retry_oom(ctx, attempt, ctx.config["generation_batch"])
    write_rows(work / "samples.jsonl", rows)
    details = dict(
        config=config.to_dict(),
        config_id=digest(config.to_dict()),
        seed=seed,
        attempts=attempts,
        rows=len(rows),
        precision="float32" if score_policy else "AMP",
    )
    write_json(work / "generation.json", details)
    return details
