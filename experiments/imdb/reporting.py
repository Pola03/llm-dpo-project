"""Plots, ZIP exports and provenance for the IMDb experiment."""

import shutil
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dpo_imdb.evaluation import GEN_METRICS, PREF_METRICS, raw_metrics, summary_tables
from dpo_imdb.runtime import artifact, digest, seed_for, write_json, write_rows
from experiments.imdb.profiles import ORIGINAL_FULL_RUNS


def plot_results(summary, path):
    path.mkdir(parents=True, exist_ok=True)
    markers = {"reference": "s", "preferred_ft": "D"}
    colors = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7.1, 4.5), layout="constrained")
    for i, row in enumerate(summary):
        x, y = row["kl_nats"], row["primary_reward"]
        color = colors(i)
        if row["kl_nats_ci_low"] is not None:
            ax.hlines(y, row["kl_nats_ci_low"], row["kl_nats_ci_high"], color=color, alpha=0.65)
            ax.vlines(
                x,
                row["primary_reward_ci_low"],
                row["primary_reward_ci_high"],
                color=color,
                alpha=0.65,
            )
        ax.scatter(
            x,
            y,
            marker=markers.get(row["run_id"], ("o", "^", "P")[max(0, i - 2) % 3]),
            color=color,
            s=60,
            label=row["label"],
            zorder=3,
        )
    ax.set(
        xlabel="Sequence forward KL to reference (nats)",
        ylabel="Mean SiEBERT P(positive)",
        title="Sentiment reward and deviation from the reference",
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="best", fontsize=9)
    save_figure(fig, path / "reward_kl")

    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    positions = np.arange(len(summary))
    for key, offset, label, marker, color in (
        ("primary_reward", -0.13, "SiEBERT", "o", "#0072B2"),
        ("secondary_reward", 0.13, "DistilBERT SST-2", "D", "#D55E00"),
    ):
        values = [row[key] for row in summary]
        ax.scatter(
            positions + offset, values, label=label, marker=marker, color=color, s=46, zorder=3
        )
        if summary[0][f"{key}_ci_low"] is not None:
            ax.vlines(
                positions + offset,
                [row[f"{key}_ci_low"] for row in summary],
                [row[f"{key}_ci_high"] for row in summary],
                color=color,
                alpha=0.8,
            )
    ax.set(ylim=(0, 1), ylabel="Mean P(positive)", title="Sentiment reward by method and evaluator")
    ax.set_xticks(
        positions, [row["label"].replace(" (initial SFT)", "\n(initial SFT)") for row in summary]
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="best")
    save_figure(fig, path / "reward_by_method")


def save_figure(fig, stem):
    for extension in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


def export_stem(ctx):
    return f"dpo_imdb_{ctx.mode}" + ("_beta_extension" if ctx.exploratory else "")


def compare_original_full_run(ctx, reference, preferences, runs):
    expected = ORIGINAL_FULL_RUNS.get(ctx.config["seed"])
    if not ctx.exploratory or expected is None:
        return None
    actual = dict(
        split_id=reference["split_id"],
        reference_id=reference["checkpoint_id"],
        pair_set_id=artifact(preferences["pair_meta"]),
        preferred_ft_id=runs["preferred_ft"]["meta"]["details"]["checkpoint_id"],
    )
    matches = {key: value == actual[key] for key, value in expected.items()}
    for key, matches_original in matches.items():
        print(
            f"Seed {ctx.config['seed']} original {key}: {'match' if matches_original else 'different'}"
        )
    return dict(seed=ctx.config["seed"], expected=expected, actual=actual, matches=matches)


def interval(row, metric):
    value = row[metric]
    lo, hi = row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]
    if value is None:
        return "NA"
    return f"{value:.3f}" if lo is None else f"{value:.3f} [{lo:.3f}, {hi:.3f}]"


def markdown_table(columns, rows):
    lines = [columns, ["---"] + ["---:"] * (len(columns) - 1), *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def write_experiment_summary(ctx, path, summary, deltas, filtering, test_stats, comparison):
    config = ctx.config
    status = "All predeclared methods are present."
    if ctx.mode == "smoke":
        status = "Debug run."
    elif ctx.exploratory:
        status = "Exploratory beta extension chosen after reviewing the original full results."
    elif list(ctx.betas) != config["betas"]:
        status = "Partial beta grid."

    sections = [
        "# IMDb sentiment generation with DPO",
        f"Mode **{ctx.mode}**, seed **{config['seed']}**. {status}",
    ]
    if comparison is not None:
        matches = [
            f"{key} {'matches' if matched else 'differs'}"
            for key, matched in comparison["matches"].items()
        ]
        sections.append("Archived run fingerprints. " + ", ".join(matches) + ".")

    train, val = (filtering["final"][key] for key in ("train", "validation"))
    actions = ", ".join(item["action"].replace("_", " ") for item in filtering["decisions"])
    sections += [
        f"Initial SFT used {config['sft_train']} training and {config['sft_validation']} validation reviews. "
        f"Preference selection retained {train['accepted']}/{train['prompts']} training pairs and "
        f"{val['accepted']}/{val['prompts']} validation pairs from {train['candidates']} and {val['candidates']} candidates. "
        f"The final reward gap was {filtering['gap']:g}. Pair selection steps were {actions}.",
        f"Each method used {config['test']} test prompts with {config['eval_samples']} samples each. "
        f"The fixed preference test retained {test_stats['accepted']}/{test_stats['prompts']} pairs. "
        f"Inputs used {config['prompt_tokens']} prompt tokens and at most {config['max_new_tokens']} generated tokens.",
        f"Initial SFT ran for {config['sft_epochs']} epoch(s) at LR {config['sft_lr']:g}. Preference methods used "
        f"{config['pref_epochs']} epoch(s), LR {config['pref_lr']:g}, AdamW weight decay {config['weight_decay']:g}, "
        f"{config['warmup_fraction']:.0%} warmup and norm clipping at {config['clip_norm']:g}. "
        "Preferred-FT averages loss over response tokens and DPO averages over pairs. "
        "Run metadata records the actual batches, precision and AMP retries.",
        "## Held-out results",
        f"Brackets show 95% prompt bootstrap CIs from {config['bootstrap_replicates']} draws "
        f"(seed {config['bootstrap_seed']}). Preference CIs require two or more accepted test pairs.",
    ]
    metrics = ("primary_reward", "secondary_reward", "kl_nats", "raw_accuracy", "relative_accuracy")
    sections.append(
        markdown_table(
            [
                "Method",
                "SiEBERT",
                "DistilBERT SST-2",
                "KL (nats)",
                "Raw preference accuracy",
                "Relative accuracy",
                "Mean tokens",
            ],
            [
                [
                    row["label"],
                    *(interval(row, key) for key in metrics),
                    f"{row['completion_length']:.2f}",
                ]
                for row in summary
            ],
        )
    )
    if deltas:
        sections += [
            "## Differences from Preferred-FT",
            "The paired bootstrap resamples the same prompts across both methods.",
            markdown_table(
                ["DPO run", "Δ SiEBERT", "Δ DistilBERT SST-2", "Δ KL (nats)"],
                [[row["run_id"], *(interval(row, key) for key in metrics[:3])] for row in deltas],
            ),
        ]
    sections += [
        "## Figures and limitations",
        "Figure 1 shows observed sentiment reward and KL with marginal confidence intervals. Figure 2 compares methods "
        "within each evaluator. The CIs describe prompt and generation variability for this seed.",
        "This study uses a small model, short completions and synthetic preferences. SiEBERT can reward classifier-specific artifacts. "
        "The secondary classifier checks agreement in sentiment trends. The KL estimate applies to EOS-stopped or horizon-capped "
        "generation. Raw preference accuracy depends on sequence length, and relative accuracy measures the training target. "
        "Preferred-FT and DPO share examples and planned updates. DPO processes two responses per pair.",
        "## AI-use disclosure",
        "OpenAI Codex generated the notebook and assisted with implementation review and local verification.",
    ]
    path.write_text("\n\n".join(sections) + "\n", encoding="utf-8")


def export_results(
    ctx,
    work,
    runs,
    generations,
    test_pairs,
    test_scores,
    manifest,
    filtering,
    scored_candidates,
    stages,
):
    generation_rows, preference_rows = raw_metrics(generations, test_scores)
    summary, deltas = summary_tables(ctx, runs, generation_rows, preference_rows, test_pairs)
    results = work / "results"
    checkpoint_id = runs["reference"]["meta"]["details"]["checkpoint_id"]
    export_config = {
        **ctx.config,
        "config_id": ctx.config_id,
        "split_id": digest(manifest),
        "reference_id": checkpoint_id,
        "split_seed": ctx.split_seed,
        "evaluated_runs": list(runs),
    }
    if ctx.exploratory:
        export_config.update(
            betas=ctx.betas, base_beta_grid=ctx.config["betas"], experiment_series="beta_extension"
        )
    write_json(work / "config.json", export_config)
    write_json(work / "environment.json", ctx.environment)
    write_json(work / "split_manifest.json", manifest)
    write_json(
        work / "run_metadata.json",
        {**stages, "training": {name: run["meta"] for name, run in runs.items()}},
    )
    for split, rows in scored_candidates.items():
        write_rows(work / "preferences" / f"{split}.jsonl", rows)
    write_rows(work / "preferences" / "test.jsonl", test_pairs)
    test_stats = stages["evaluation"]["test_pairs"]["details"]
    write_json(work / "preferences" / "pair_statistics.json", {**filtering, "test": test_stats})
    logs = work / "logs"
    logs.mkdir()
    for run_id, run in runs.items():
        shutil.copyfile(run["path"] / "training.csv", logs / f"{run_id}_training.csv")

    write_rows(results / "generations.jsonl", generation_rows)
    gen_columns = [
        "run_id",
        "sample_id",
        "source_review_id",
        "sample_index",
        "label",
        "policy_logp",
        "reference_logp",
        "ended_with_eos",
        *GEN_METRICS,
    ]
    pd.DataFrame(generation_rows)[gen_columns].to_csv(
        results / "generation_metrics.csv", index=False
    )
    pair_columns = [
        "run_id",
        "pair_id",
        "source_review_id",
        "chosen_length",
        "rejected_length",
        "reward_gap",
        "policy_chosen_logp",
        "policy_rejected_logp",
        "ref_chosen_logp",
        "ref_rejected_logp",
        "raw_margin",
        "relative_margin",
        *PREF_METRICS,
    ]
    pd.DataFrame(preference_rows, columns=pair_columns).to_csv(
        results / "preference_metrics.csv", index=False
    )
    pd.DataFrame(summary).to_csv(results / "summary.csv", index=False)
    write_json(results / "summary.json", summary)
    delta_columns = [
        "run_id",
        "baseline",
        "prompts",
        *[
            f"{metric}{suffix}"
            for metric in ("primary_reward", "secondary_reward", "kl_nats")
            for suffix in ("", "_ci_low", "_ci_high")
        ],
    ]
    pd.DataFrame(deltas, columns=delta_columns).to_csv(
        results / "paired_differences.csv", index=False
    )
    example_rng = np.random.default_rng(seed_for(ctx, "qualitative"))
    selected_prompts = set(
        example_rng.choice(
            sorted({row["source_review_id"] for row in generation_rows}),
            size=min(4, ctx.config["test"]),
            replace=False,
        )
    )
    examples = [
        row
        for row in generation_rows
        if row["source_review_id"] in selected_prompts and row["sample_index"] == 0
    ]
    write_rows(results / "qualitative_examples.jsonl", examples)
    plot_results(summary, work / "figures")
    write_experiment_summary(
        ctx,
        results / "experiment_summary.md",
        summary,
        deltas,
        filtering,
        test_stats,
        stages.get("comparison_to_original_full"),
    )

    archive_path = work / f"{export_stem(ctx)}_seed_{ctx.config['seed']}_results.zip"
    files = sorted(path for path in work.rglob("*") if path.is_file())
    with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, path.relative_to(work).as_posix())
    return dict(
        models=list(runs),
        generations=len(generation_rows),
        accepted_test_pairs=len(test_pairs),
        archive=archive_path.name,
        debug_only=ctx.mode == "smoke",
    )
