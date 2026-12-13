"""Run the IMDb study from data preparation through training and export."""

import json
import math
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

import pandas as pd
import torch

from dpo_imdb.data import check_splits, index_by, join_on, prepare_splits, tokenizer_from
from dpo_imdb.evaluation import model_preflight
from dpo_imdb.preferences import (
    REFERENCE_SCORE_PROTOCOL,
    check_cached_scores,
    check_pairs,
    generation_config,
    make_pairs,
    pair_token_id,
    reference_pair_scores,
    score_generations,
    write_rewards,
    write_samples,
)
from dpo_imdb.runtime import (
    RunContext,
    artifact,
    atomic_json,
    digest,
    read_json,
    read_rows,
    retry_oom,
    run_stage,
    seed_everything,
    seed_for,
    write_json,
    write_rows,
)
from dpo_imdb.training import check_checkpoint, load_lm, run_training
from experiments.imdb.reporting import compare_original_full_run, export_results, export_stem


def run_seed(ctx: RunContext, base: Path, expected_split_id: str | None = None):
    seed = ctx.config["seed"]
    seed_everything(ctx, seed)
    print(f"\n=== {ctx.mode} | training seed {seed} | IMDb split seed {ctx.split_seed} ===")
    reference = prepare_reference(ctx, base, expected_split_id)
    preferences = prepare_preference_stages(ctx, reference)
    runs = train_preference_runs(ctx, reference, preferences)
    comparison, generations, test_pairs, test_scores, eval_meta = evaluate_runs(
        ctx, reference, runs, preferences["gap"]
    )
    filtering = read_json(reference["root"] / "preferences" / "pair_statistics.json")
    stages = dict(
        splits=reference["split_meta"],
        candidates_and_oracle=preferences["candidate_meta"],
        preferences=preferences["pair_meta"],
        reference_scores=preferences["cache_meta"],
        sanity=preferences["sanity_meta"],
        evaluation=eval_meta,
    )
    original_comparison = compare_original_full_run(ctx, reference, preferences, runs)
    if original_comparison is not None:
        stages["comparison_to_original_full"] = original_comparison
    output = comparison / "export"
    metadata = run_stage(
        ctx,
        output,
        "report",
        dict(
            training={name: artifact(run["meta"]) for name, run in runs.items()},
            inputs=digest(stages),
            export_version=4,
        ),
        lambda work: export_results(
            ctx,
            work,
            runs,
            generations,
            test_pairs,
            test_scores,
            reference["manifest"],
            filtering,
            {"train": preferences["train"], "validation": preferences["validation"]},
            stages,
        ),
    )
    archive = output / metadata["details"]["archive"]
    print(f"Results for seed {seed}: {archive}")
    return dict(
        seed=seed,
        split_id=reference["split_id"],
        reference_path=reference["path"],
        output=output,
        archive=archive,
        export_meta=metadata,
    )


def run_seed_sweep(base: Path, contexts: Sequence[RunContext]):
    if not contexts:
        raise ValueError("Select at least one training seed.")
    first = contexts[0]
    if any(
        (ctx.mode, ctx.betas, ctx.exploratory) != (first.mode, first.betas, first.exploratory)
        for ctx in contexts
    ):
        raise ValueError("Use the same experiment profile and betas for every seed in a sweep.")

    completed = []
    split_id = None
    for ctx in contexts:
        result = run_seed(ctx, base, split_id)
        split_id = result["split_id"]
        completed.append(result)

    summary = pd.concat(
        [pd.read_csv(result["output"] / "results" / "summary.csv") for result in completed],
        ignore_index=True,
    )
    seed_suffix = "_".join(str(result["seed"]) for result in completed)
    path = base / f"{export_stem(first)}_seeds_{seed_suffix}_summary.csv"
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    summary.to_csv(temporary, index=False)
    temporary.replace(path)
    columns = [
        "seed",
        "label",
        "primary_reward",
        "secondary_reward",
        "kl_nats",
        "relative_accuracy",
        "test_pairs",
        "optimizer_updates",
        "training_seconds",
    ]
    print(summary[columns].to_string(index=False))
    print("Summary across selected seeds:", path)
    return completed


# Study stages


def write_initial_metadata(ctx, path, manifest, reference_id=None):
    atomic_json(
        path / "config.json",
        {
            **ctx.config,
            "config_id": ctx.config_id,
            "split_id": digest(manifest),
            "split_seed": ctx.split_seed,
            "reference_id": reference_id,
        },
    )
    if not (path / "environment.json").exists():
        atomic_json(path / "environment.json", ctx.environment)


def prepare_reference(ctx, base, expected_split_id=None):
    path = base / f"{ctx.mode}-{ctx.config_id[:16]}"
    split_meta = run_stage(
        ctx, path / "splits", "splits", {}, lambda work: prepare_splits(ctx, work)
    )
    manifest = read_json(path / "splits" / "split_manifest.json")
    check_splits(ctx, manifest)
    split_id = digest(manifest)
    if expected_split_id is not None and split_id != expected_split_id:
        raise ValueError(
            "The IMDb split manifest differs across seeds. Check the split seed and configuration."
        )
    split_root = path / split_id[:16]
    write_initial_metadata(ctx, split_root, manifest)
    reference_path = split_root / "reference"
    meta = run_stage(
        ctx,
        reference_path,
        "reference",
        {"split_artifact": artifact(split_meta)},
        lambda work: run_training(
            ctx,
            work,
            "initial_sft",
            None,
            manifest["sft_train"],
            manifest["sft_validation"],
            None,
            digest([ctx.config["lm"], ctx.config["lm_revision"]]),
        ),
    )
    check_checkpoint(reference_path, meta)
    reference_id = meta["details"]["checkpoint_id"]
    root = split_root / f"ref-{reference_id[:16]}"
    write_initial_metadata(ctx, root, manifest, reference_id)
    tokenizer = tokenizer_from(ctx, reference_path)
    eos = tokenizer.eos_token_id
    pref_config = generation_config(
        eos, ctx.config["pref_temperature"], ctx.config["pref_top_p"], ctx.config["max_new_tokens"]
    )
    eval_config = generation_config(
        eos, ctx.config["eval_temperature"], ctx.config["eval_top_p"], ctx.config["max_new_tokens"]
    )
    prompts = {
        split: [{**row, "split": split} for row in manifest[split]]
        for split in ("pref_train", "pref_validation", "test")
    }
    print("Run directory:", root)
    return dict(
        root=root,
        path=reference_path,
        checkpoint_id=reference_id,
        meta=meta,
        tokenizer=tokenizer,
        pref_config=pref_config,
        eval_config=eval_config,
        prompts=prompts,
        manifest=manifest,
        split_meta=split_meta,
        split_id=split_id,
    )


def preference_candidates(ctx, reference, part, start, count):
    sample_dir = reference["root"] / "candidates" / part
    score_dir = reference["root"] / "oracle" / part
    prompts = reference["prompts"]["pref_train"] + reference["prompts"]["pref_validation"]
    candidate_meta = run_stage(
        ctx,
        sample_dir,
        "candidates",
        dict(
            reference_id=reference["checkpoint_id"],
            prompts=digest(prompts),
            start=start,
            count=count,
        ),
        lambda work: write_samples(
            ctx,
            work,
            reference["path"],
            reference["tokenizer"],
            prompts,
            "preference",
            start,
            count,
            reference["pref_config"],
            seed_for(ctx, "candidates", part),
            False,
        ),
    )
    rows = read_rows(sample_dir / "samples.jsonl")
    score_meta = run_stage(
        ctx,
        score_dir,
        "oracle",
        {"candidates": artifact(candidate_meta)},
        lambda work: write_rewards(ctx, work, rows, "primary"),
    )
    return join_on(rows, read_rows(score_dir / "scores.jsonl"), "sample_id"), [
        candidate_meta,
        score_meta,
    ]


def choose_preference_rows(candidates, threshold):
    splits = {
        name: make_pairs([row for row in candidates if row["split"] == f"pref_{name}"], threshold)
        for name in ("train", "validation")
    }
    return {name: result[0] for name, result in splits.items()}, {
        name: result[1] for name, result in splits.items()
    }


def prepare_preferences(ctx, reference):
    prompts = reference["prompts"]
    eos = reference["tokenizer"].eos_token_id
    base_gap = ctx.config["min_reward_gap"]
    candidates, metadata = preference_candidates(
        ctx, reference, "initial", 0, ctx.config["initial_candidates"]
    )
    pairs, stats = choose_preference_rows(candidates, base_gap)
    decisions = [dict(action="initial", threshold=base_gap, stats=stats)]
    if ctx.mode != "smoke" and len(pairs["train"]) < ctx.config["min_pairs"]:
        print("Too few training pairs at the initial gap. Sampling two extra responses per prompt.")
        extra, extra_meta = preference_candidates(
            ctx,
            reference,
            "extra",
            ctx.config["initial_candidates"],
            ctx.config["extra_candidates"],
        )
        candidates.extend(extra)
        metadata.extend(extra_meta)
        pairs, stats = choose_preference_rows(candidates, base_gap)
        decisions.append(dict(action="extra_candidates", threshold=base_gap, stats=stats))
    gap = base_gap
    if (
        len(pairs["train"]) < ctx.config["min_pairs"]
        and ctx.mode != "smoke"
        and ctx.config["allow_lower_gap"]
    ):
        gap = ctx.config["fallback_reward_gap"]
        print(f"Using predeclared reward gap {gap} for both development splits.")
        pairs, stats = choose_preference_rows(candidates, gap)
        decisions.append(dict(action="lower_gap", threshold=gap, stats=stats))

    def persist(work):
        for split, rows in pairs.items():
            check_pairs(ctx, rows, prompts[f"pref_{split}"], gap, eos)
            write_rows(work / f"{split}.jsonl", rows)
        write_json(work / "pair_statistics.json", dict(gap=gap, final=stats, decisions=decisions))
        return {
            "threshold": gap,
            "train": len(pairs["train"]),
            "validation": len(pairs["validation"]),
        }

    path = reference["root"] / "preferences"
    pair_meta = run_stage(
        ctx, path, "pairs", {"candidate_artifacts": [artifact(meta) for meta in metadata]}, persist
    )
    pairs = {split: read_rows(path / f"{split}.jsonl") for split in ("train", "validation")}
    for split, rows in pairs.items():
        check_pairs(ctx, rows, prompts[f"pref_{split}"], gap, eos)
    print("Final preference filtering:", json.dumps(stats, indent=2))
    if len(pairs["train"]) < ctx.config["min_pairs"]:
        advice = (
            "Switch to small mode for all methods."
            if ctx.mode == "full"
            else "Inspect the saved candidates and statistics."
        )
        raise RuntimeError(
            f"Retained {len(pairs['train'])} training pairs, need {ctx.config['min_pairs']}. "
            f"{advice} Statistics: {path / 'pair_statistics.json'}"
        )
    return pairs, gap, pair_meta, metadata


def cache_reference(ctx, work, rows, reference):
    reference_id = reference["checkpoint_id"]
    scores, attempts = retry_oom(
        ctx,
        lambda batch: reference_pair_scores(ctx, rows, reference["path"], reference_id, batch),
        max(1, ctx.config["scoring_batch"] // 2),
    )
    check_cached_scores(rows, scores, reference_id)
    write_rows(work / "scores.jsonl", scores)
    return dict(
        reference_id=reference_id,
        pairs=len(scores),
        protocol=REFERENCE_SCORE_PROTOCOL,
        attempts=attempts,
    )


def prepare_preference_stages(ctx, reference):
    pairs, gap, pair_meta, candidate_meta = prepare_preferences(ctx, reference)
    root, reference_id = reference["root"], reference["checkpoint_id"]
    pair_rows = pairs["train"] + pairs["validation"]
    ref_cache = root / "reference_scores"
    cache_meta = run_stage(
        ctx,
        ref_cache,
        "reference_scores",
        dict(
            reference_id=reference_id, pairs=artifact(pair_meta), protocol=REFERENCE_SCORE_PROTOCOL
        ),
        lambda work: cache_reference(ctx, work, pair_rows, reference),
    )
    scores = read_rows(ref_cache / "scores.jsonl")
    checked = check_cached_scores(pair_rows, scores, reference_id)
    train = [row for row in checked if row["split"] == "pref_train"]
    validation = [row for row in checked if row["split"] == "pref_validation"]
    sanity_inputs = dict(
        reference_id=reference_id,
        scores=artifact(cache_meta),
        diagnostic_update_precision="float32",
    )
    sanity_path = root / "sanity"
    diagnostic_beta = max(ctx.betas, default=0.3) if ctx.exploratory else 0.5
    if ctx.exploratory:
        sanity_inputs["diagnostic_beta"] = diagnostic_beta
        sanity_path = root / "sanity_beta_extension"
    sanity_meta = run_stage(
        ctx,
        sanity_path,
        "sanity",
        sanity_inputs,
        lambda work: model_preflight(
            ctx,
            work,
            reference["path"],
            reference["meta"],
            train,
            reference["prompts"]["pref_train"],
            reference["eval_config"],
            beta=diagnostic_beta,
        ),
    )
    return dict(
        train=train,
        validation=validation,
        gap=gap,
        pair_meta=pair_meta,
        candidate_meta=candidate_meta,
        cache_meta=cache_meta,
        sanity_meta=sanity_meta,
    )


def train_preference_runs(ctx, reference, preferences):
    reference_id = reference["checkpoint_id"]
    pair_id = artifact(preferences["pair_meta"])
    runs = {
        "reference": dict(
            method="reference", beta=None, path=reference["path"], meta=reference["meta"]
        ),
        "preferred_ft": dict(method="preferred_ft", beta=None),
        **{f"dpo_beta_{beta:g}": dict(method="dpo", beta=beta) for beta in ctx.betas},
    }
    for run_id, specification in runs.items():
        if run_id == "reference":
            continue
        model_path = reference["root"] / "checkpoints" / run_id
        method, beta = specification["method"], specification["beta"]
        meta = run_stage(
            ctx,
            model_path,
            "train",
            dict(
                reference_id=reference_id,
                pair_set=pair_id,
                scores=artifact(preferences["cache_meta"]),
                method=method,
                beta=beta,
            ),
            lambda work: run_training(
                ctx,
                work,
                method,
                beta,
                preferences["train"],
                preferences["validation"],
                reference["path"],
                reference_id,
                pair_id,
            ),
        )
        check_checkpoint(model_path, meta)
        specification.update(path=model_path, meta=meta)
        details = meta["details"]
        assert (
            details["starting_checkpoint_id"] == reference_id and details["pair_set_id"] == pair_id
        )
        baseline = runs["preferred_ft"]["meta"]["details"]
        assert all(
            details[key] == baseline[key]
            for key in (
                "epoch_order_ids",
                "training_set_size",
                "effective_batch",
                "planned_updates",
            )
        )
    return runs


def check_sample_grid(ctx, rows, runs, prompts, samples_per_prompt, eos):
    expected = {
        (run_id, prompt["source_review_id"], i)
        for run_id in runs
        for prompt in prompts
        for i in range(samples_per_prompt)
    }
    observed = {(row["run_id"], row["source_review_id"], row["sample_index"]) for row in rows}
    assert len(rows) == len(expected) and observed == expected
    index_by(rows, "sample_id")
    source = index_by(prompts, "source_review_id")
    for row in rows:
        response = row["completion_ids"]
        assert row["prompt_ids"] == source[row["source_review_id"]]["prompt_ids"]
        assert (
            len(response) == row["completion_length"]
            and 1 <= len(response) <= ctx.config["max_new_tokens"]
        )
        assert eos not in response[:-1] and row["ended_with_eos"] == (response[-1] == eos)
        assert row["early_eos"] == (len(response) < ctx.config["max_new_tokens"])
        assert not row["early_eos"] or row["ended_with_eos"]


def reference_eval_scores(ctx, work, generations, reference_path, eos, self_score_batch):
    def attempt(batch_size):
        model = load_lm(ctx, reference_path, frozen=True)
        with torch.inference_mode():
            return [
                dict(sample_id=row["sample_id"], reference_logp=value)
                for run_id, rows in generations.items()
                for row, value in zip(
                    rows,
                    score_generations(
                        ctx,
                        model,
                        rows,
                        eos,
                        min(batch_size, self_score_batch) if run_id == "reference" else batch_size,
                    ),
                )
            ]

    scores, attempts = retry_oom(ctx, attempt, ctx.config["scoring_batch"])
    reference = join_on(
        generations["reference"],
        [row for row in scores if row["sample_id"].startswith("reference:")],
        "sample_id",
    )
    errors = [
        abs(row["policy_logp"] - row["reference_logp"]) / row["completion_length"]
        for row in reference
    ]
    assert max(errors) <= ctx.config["fp32_score_atol_per_token"], max(errors)
    write_rows(work / "scores.jsonl", scores)
    return dict(max_reference_error_per_token=max(errors), attempts=attempts, rows=len(scores))


def write_test_pairs(ctx, work, rows, prompts, threshold, eos):
    candidates = [row for row in rows if row["run_id"] == "reference" and row["sample_index"] < 2]
    assert len(candidates) == 2 * len(prompts)
    pairs, stats = make_pairs(candidates, threshold)
    check_pairs(ctx, pairs, prompts, threshold, eos)
    write_rows(work / "test.jsonl", pairs)
    write_json(work / "pair_statistics.json", stats)
    print("Fixed test preference pairs:", stats["accepted"], "of", stats["prompts"])
    return stats


def write_test_scores(ctx, work, pairs, model_path, checkpoint_id):
    scores, attempts = [], []
    if pairs:
        scores, attempts = retry_oom(
            ctx,
            lambda batch: reference_pair_scores(ctx, pairs, model_path, checkpoint_id, batch),
            max(1, ctx.config["scoring_batch"] // 2),
        )
    write_rows(
        work / "scores.jsonl",
        [
            dict(
                pair_id=row["pair_id"],
                token_id=row["token_id"],
                checkpoint_id=checkpoint_id,
                policy_chosen_logp=row["ref_chosen_logp"],
                policy_rejected_logp=row["ref_rejected_logp"],
            )
            for row in scores
        ],
    )
    return dict(checkpoint_id=checkpoint_id, rows=len(scores), attempts=attempts)


def evaluate_runs(ctx, reference, runs, threshold):
    root, ref_path, ref_id = reference["root"], reference["path"], reference["checkpoint_id"]
    tokenizer, prompts = reference["tokenizer"], reference["prompts"]["test"]
    eos, eval_config = tokenizer.eos_token_id, reference["eval_config"]
    generation_meta, by_run = {}, {}
    for run_id, spec in runs.items():
        path = root / "generations" / run_id
        generation_meta[run_id] = run_stage(
            ctx,
            path,
            "generate",
            dict(checkpoint_id=spec["meta"]["details"]["checkpoint_id"], prompts=digest(prompts)),
            lambda work: write_samples(
                ctx,
                work,
                spec["path"],
                tokenizer,
                prompts,
                run_id,
                0,
                ctx.config["eval_samples"],
                eval_config,
                seed_for(ctx, "evaluation", run_id),
                True,
            ),
        )
        by_run[run_id] = read_rows(path / "samples.jsonl")
    rows = [row for samples in by_run.values() for row in samples]
    check_sample_grid(ctx, rows, runs, prompts, ctx.config["eval_samples"], eos)
    input_ids = {name: artifact(meta) for name, meta in generation_meta.items()}
    comparison_root = root / "comparisons" / digest(list(runs))[:16]

    score_path = comparison_root / "reference_scores"
    # Match the original policy-scoring batch size for the reference self-check.
    self_score_batch = generation_meta["reference"]["details"]["attempts"][-1]["batch_size"]
    ref_meta = run_stage(
        ctx,
        score_path,
        "evaluation_reference",
        dict(generations=input_ids, reference_id=ref_id, self_score_batch=self_score_batch),
        lambda work: reference_eval_scores(ctx, work, by_run, ref_path, eos, self_score_batch),
    )
    generations = join_on(rows, read_rows(score_path / "scores.jsonl"), "sample_id")
    reward_meta = {}
    for name in ("primary", "secondary"):
        path = comparison_root / name
        reward_meta[name] = run_stage(
            ctx,
            path,
            "evaluation_rewards",
            dict(generations=input_ids, evaluator=name),
            lambda work: write_rewards(ctx, work, rows, name),
        )
        generations = join_on(generations, read_rows(path / "scores.jsonl"), "sample_id")

    test_pair_path = comparison_root / "test_pairs"
    test_pair_meta = run_stage(
        ctx,
        test_pair_path,
        "test_pairs",
        dict(
            reference_generations=input_ids["reference"],
            oracle_scores=artifact(reward_meta["primary"]),
            threshold=threshold,
        ),
        lambda work: write_test_pairs(ctx, work, generations, prompts, threshold, eos),
    )
    pairs = read_rows(test_pair_path / "test.jsonl")
    check_pairs(ctx, pairs, prompts, threshold, eos)
    pair_scores, test_score_meta = {}, {}
    for run_id, spec in runs.items():
        path = comparison_root / "test_scores" / run_id
        checkpoint_id = spec["meta"]["details"]["checkpoint_id"]
        test_score_meta[run_id] = run_stage(
            ctx,
            path,
            "test_scores",
            dict(test_pairs=artifact(test_pair_meta), checkpoint_id=checkpoint_id),
            lambda work: write_test_scores(ctx, work, pairs, spec["path"], checkpoint_id),
        )
        merged = join_on(pairs, read_rows(path / "scores.jsonl"), "pair_id")
        for row in merged:
            assert row["checkpoint_id"] == checkpoint_id and row["token_id"] == pair_token_id(row)
            assert all(
                math.isfinite(row[key]) and row[key] <= 0
                for key in ("policy_chosen_logp", "policy_rejected_logp")
            )
        pair_scores[run_id] = merged
    return (
        comparison_root,
        generations,
        pairs,
        pair_scores,
        {
            "generation": generation_meta,
            "reference": ref_meta,
            "reward": reward_meta,
            "test_pairs": test_pair_meta,
            "test_scores": test_score_meta,
        },
    )
