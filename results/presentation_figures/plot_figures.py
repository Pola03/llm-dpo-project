"""Rebuild slides 11 and 12 from the archived CSVs with Python and Matplotlib.

Run from any directory: python path/to/plot_figures.py
Pass --report to export versions sized for a single column of report.tex.
The script writes all outputs next to itself. No models are loaded.
"""

import argparse
import csv
import re
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FixedLocator


OUTPUT = Path(__file__).resolve().parent
FULL = OUTPUT.parent / "full"
REPORT = OUTPUT.parents[1] / "IMPLEMENTATION_AND_RESULTS.md"
SEEDS = (42, 123, 456, 789, 2024)
BASELINES = ("reference", "preferred_ft")
BETAS = ("0.05", "0.1", "0.2", "0.3", "0.5")
DPO = tuple(f"dpo_beta_{beta}" for beta in BETAS)
EXPLORATORY = frozenset(("dpo_beta_0.2", "dpo_beta_0.3"))
POLICIES = BASELINES + DPO
LABELS = dict(zip(POLICIES, ("Reference", "Preferred-FT", *(f"DPO beta={b}" for b in BETAS))))
COMBINED_LABELS = {label: policy for policy, label in LABELS.items() if policy != "reference"}
COMBINED_LABELS["Referencia"] = "reference"
METRICS = (
    ("primary_reward", 100, "siebert_pct", "de_entre_semillas_siebert_pct", "siebert_pct"),
    ("secondary_reward", 100, "distilbert_pct", "de_entre_semillas_distilbert_pct", "distilbert_pct"),
    ("kl_nats", 1, "kl_nats", "de_entre_semillas_kl_nats", "kl_nats_per_completion"),
)
BACKGROUND = "#FFF8F2"
RED = "#D00038"
CORAL = "#E89B91"
MUSTARD = "#A36B17"
OLIVE = "#4D4E40"
TEXT = "#1E150C"
SECONDARY = "#71473D"
GRID = "#E1C5B4"
FOOTNOTE = "Error bars show mean ± 1 sample SD across five seeds.  * Exploratory, added after the original sweep."
REPORT_FOOTNOTE = "Mean ± 1 sample SD across five seeds."
DPI = 320


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index(rows, key, expected, source):
    result = {}
    for row in rows:
        item = key(row)
        if item in result:
            raise ValueError(f"{source}: duplicate {item}")
        result[item] = row
    if result.keys() != set(expected):
        raise ValueError(f"{source}: unexpected row coverage: {result.keys() ^ set(expected)}")
    return result


def check_close(observed, expected, tolerance, source):
    if not isclose(observed, expected, rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{source}: {observed} differs from {expected}")


def load_runs():
    original = tuple(policy for policy in POLICIES if policy not in EXPLORATORY)
    original_rows = {}
    columns = tuple(metric[0] for metric in METRICS)
    for seed in SEEDS:
        path = FULL / f"seed_{seed}" / "summary.csv"
        keys = {(seed, policy) for policy in original}
        original_rows.update(index(read_csv(path), run_key, keys, path.name + f" seed {seed}"))

    original_summary = index(
        read_csv(FULL / "summary_by_seed.csv"), run_key, original_rows, "Original combined summary"
    )
    for key, row in original_rows.items():
        for column in columns:
            check_close(float(row[column]), float(original_summary[key][column]), 1e-12, key)

    extension_keys = {(seed, policy) for seed in SEEDS for policy in (*BASELINES, *EXPLORATORY)}
    extension = index(
        read_csv(FULL / "beta_extension" / "summary_by_seed.csv"),
        run_key, extension_keys, "Beta extension",
    )
    baseline_diff = {column: 0.0 for column in columns}
    for seed in SEEDS:
        for policy in BASELINES:
            key = (seed, policy)
            for column in columns:
                delta = abs(float(extension[key][column]) - float(original_rows[key][column]))
                check_close(delta, 0.0, 1e-10, f"Repeated baseline {key}, {column}")
                baseline_diff[column] = max(baseline_diff[column], delta)
    print("Maximum original/extension baseline differences in raw units:", baseline_diff)
    return {**original_rows, **{key: row for key, row in extension.items() if key[1] in EXPLORATORY}}


def run_key(row):
    return int(row["seed"]), row["run_id"]


def aggregate(runs):
    rows = read_csv(FULL / "comparacion_cinco_semillas.csv")
    per_seed = index(
        (row for row in rows if row["nivel"] == "por_semilla"),
        lambda row: (int(row["semilla"]), COMBINED_LABELS[row["metodo"]]),
        runs, "Consolidated seed rows",
    )
    averages = index(
        (row for row in rows if row["nivel"] == "promedio"),
        lambda row: COMBINED_LABELS[row["metodo"]], POLICIES, "Consolidated averages",
    )
    stats = {}
    for policy in POLICIES:
        if int(averages[policy]["n_semillas"]) != len(SEEDS):
            raise ValueError(f"Incorrect consolidated seed count: {policy}")
        policy_stats = {}
        for source, scale, consolidated, sd_column, output in METRICS:
            values = []
            for seed in SEEDS:
                key = (seed, policy)
                value = float(runs[key][source]) * scale
                if not isfinite(value) or (scale == 100 and not 0 <= value <= 100):
                    raise ValueError(f"{key}: invalid {source}: {value}")
                check_close(value, float(per_seed[key][consolidated]), 5.00001e-7, key)
                values.append(value)
            average, sd = mean(values), stdev(values)  # Equal weights, sample SD (ddof=1).
            check_close(average, float(averages[policy][consolidated]), 5.00001e-7, policy)
            check_close(sd, float(averages[policy][sd_column]), 5.00001e-7, policy)
            policy_stats[output + "_mean"] = average
            policy_stats[output + "_sd"] = sd
        stats[policy] = policy_stats
    return stats


def check_report(stats, runs):
    if not REPORT.is_file():
        print("Report unavailable; consolidated CSV checks passed.")
        return
    report = REPORT.read_text(encoding="utf-8")
    section = report.split("### 3.1.", 1)[1].split("### 3.2.", 1)[0]
    table = [line.replace("*", "").split("|")[1:-1] for line in section.splitlines()
             if line.startswith("|") and "±" in line]
    expected_labels = [
        LABELS[policy].replace("beta=", "β=") + (", exploratory" if policy in EXPLORATORY else "")
        for policy in POLICIES
    ]
    if [cells[0].strip() for cells in table] != expected_labels:
        raise ValueError("Unexpected policies in report section 3.1")
    for policy, cells in zip(POLICIES, table):
        numbers = re.findall(r"\d+\.\d+", " ".join(cells[1:]))
        for actual, shown in zip(stats[policy].values(), numbers, strict=True):
            decimals = len(shown.split(".")[1])
            if f"{actual:.{decimals}f}" != shown:
                raise ValueError(f"Report mismatch for {policy}: {actual} vs {shown}")
    print("All 42 aggregate values agree with the rounded report table.")
    delta_section = report.split("### 3.2.", 1)[1].split("### 3.3.", 1)[0]
    delta_table = [line.replace("*", "").split("|")[1:-1] for line in delta_section.splitlines()
                   if line.startswith("|") and "+" in line]
    if [cells[0].strip() for cells in delta_table] != [*map(str, SEEDS), "Mean ± SD"]:
        raise ValueError("Unexpected seeds in report section 3.2")
    for policy, cell in zip(DPO, range(3, 8)):
        effects = [
            100 * (float(runs[seed, policy]["primary_reward"])
                   - float(runs[seed, "preferred_ft"]["primary_reward"]))
            for seed in SEEDS
        ]
        observed = [f"{effect:+.1f}" for effect in effects]
        observed.append(f"{mean(effects):+.1f} ± {stdev(effects):.1f}")
        if observed != [cells[cell].strip() for cells in delta_table]:
            raise ValueError(f"Report paired SiEBERT differences disagree for {policy}")
    print("The 25 per-seed SiEBERT differences and their summaries agree with the report.")


def check_paired(runs):
    path = FULL / "paired_differences_by_seed.csv"
    keys = {(seed, policy) for seed in SEEDS for policy in DPO if policy not in EXPLORATORY}
    intervals = index(read_csv(path), run_key, keys, path.name)
    for (seed, policy), row in intervals.items():
        if row["baseline"] != "preferred_ft":
            raise ValueError(f"Unexpected paired baseline: {row['baseline']}")
        for column, *_ in METRICS:
            effect = float(runs[seed, policy][column]) - float(runs[seed, "preferred_ft"][column])
            check_close(effect, float(row[column]), 1e-10, (seed, policy, column))
    for policy in DPO:
        if policy in EXPLORATORY:
            continue
        counts = tuple(
            sum(float(intervals[seed, policy][column + "_ci_low"]) > 0 for seed in SEEDS)
            for column in ("primary_reward", "secondary_reward")
        )
        print(f"{policy}: original paired intervals above zero (SiEBERT, DistilBERT) = {counts}")
    print("No extension paired intervals in the audited export.")


def write_stats(stats):
    rows = [
        {"policy": LABELS[policy], "beta": policy.removeprefix("dpo_beta_") if policy in DPO else "",
         "exploratory": policy in EXPLORATORY, "n_seeds": len(SEEDS), **stats[policy]}
        for policy in POLICIES
    ]
    with (OUTPUT / "aggregate_statistics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def set_style():
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next(face for face in ("Aileron", "Arial", "Liberation Sans", "DejaVu Sans")
                  if face in installed)
    print(f"Typeface: {family}")
    plt.rcParams.update({
        "font.family": family, "font.size": 14, "text.color": TEXT,
        "axes.labelcolor": TEXT, "axes.labelsize": 16,
        "axes.edgecolor": SECONDARY, "axes.linewidth": 0.8,
        "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "xtick.labelsize": 13, "ytick.labelsize": 13,
        "figure.facecolor": BACKGROUND, "axes.facecolor": "none",
        "pdf.fonttype": 42, "svg.fonttype": "path", "svg.hashsalt": "love-at-first-fine-tune",
    })


def make_axes(left, bottom, right, top, report):
    # Match the report's 84 mm column width so the font sizes transfer directly to LaTeX.
    figsize = (3.31, 3.10) if report else (9.9, 6)
    figure, ax = plt.subplots(figsize=figsize, dpi=DPI)
    figure.subplots_adjust(left=left, bottom=bottom, right=right, top=top)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.55 if report else 0.75)
    if report:
        ax.tick_params(length=2.5, width=0.6, pad=3)
        figure.text(left, 0.036, REPORT_FOOTNOTE, color=SECONDARY, fontsize=7.5, va="bottom")
    else:
        ax.tick_params(length=3.5, width=0.8, pad=6)
        figure.text(left, 0.039, FOOTNOTE, color=SECONDARY, fontsize=11, va="baseline")
    return figure, ax


def scatter_point(ax, x, y, x_sd, y_sd, color, exploratory, report):
    # Leave a gap under a hollow marker, including in the transparent export.
    gap_x, gap_y = (0.023, 0.42) if exploratory else (0, 0)
    stroke = 0.8 if report else 1.2
    line = dict(color=color, alpha=0.76, linewidth=stroke, zorder=3)
    cap = dict(color=color, alpha=0.76, markersize=4 if report else 6.5, markeredgewidth=stroke,
               linestyle="none", zorder=3)
    if x_sd:
        ax.hlines([y, y], [x - x_sd, x + gap_x], [x - gap_x, x + x_sd], **line)
        ax.plot([x - x_sd, x + x_sd], [y, y], marker="|", **cap)
    ax.vlines([x, x], [y - y_sd, y + gap_y], [y - gap_y, y + y_sd], **line)
    ax.plot([x, x], [y - y_sd, y + y_sd], marker="_", **cap)
    ax.plot(x, y, marker="o", markersize=4.8 if report else 9,
            markeredgewidth=1.15 if report else 1.9, markeredgecolor=color,
            markerfacecolor="none" if exploratory else color, zorder=4)


def reward_kl(stats, report=False):
    bounds = (0.156, 0.225, 0.98, 0.959) if report else (0.105, 0.175, 0.97, 0.948)
    figure, ax = make_axes(*bounds, report=report)
    ax.set(xlim=(-0.105, 2.71), ylim=(51, 84.9),
           xlabel="KL divergence from reference (nats per completion)",
           ylabel="SiEBERT positive sentiment probability (%)")
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1, 1.5, 2, 2.5]))
    ax.yaxis.set_major_locator(FixedLocator(range(55, 85, 5)))
    ax.xaxis.labelpad = 11
    ax.yaxis.labelpad = 12
    # Anchor labels beside or above the local error bars to keep the cluster legible.
    label_offsets = ((13, -2), (-10, 25), (14, 25), (-14, 25),
                     (50, -9), (-37, 4), (13, -23))
    if report:
        ax.set(xlabel="KL to reference (nats per completion)",
               ylabel="SiEBERT positive probability (%)")
        ax.xaxis.labelpad = 5
        ax.yaxis.labelpad = 6
        label_offsets = ((7, 0), (-6, 15), (10, 16), (-7, 16),
                         (17, -1), (-13, 4), (7, -13))
    for policy, (dx, dy) in zip(POLICIES, label_offsets):
        values = stats[policy]
        x, y = values["kl_nats_per_completion_mean"], values["siebert_pct_mean"]
        exploratory = not report and policy in EXPLORATORY
        color = {"reference": OLIVE, "preferred_ft": MUSTARD}.get(policy, RED)
        scatter_point(ax, x, y, values["kl_nats_per_completion_sd"], values["siebert_pct_sd"],
                      color, exploratory, report)
        label = LABELS[policy] if policy in BASELINES else (
            f"β = {policy.removeprefix('dpo_beta_')}" + ("*" if exploratory else "")
        )
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", color=color,
                    fontsize=8.5 if report else 14)
    return figure


def reward_by_method(stats, report=False):
    bounds = (0.156, 0.170, 0.98, 0.867) if report else (0.105, 0.152, 0.977, 0.887)
    figure, ax = make_axes(*bounds, report=report)
    centers = (-0.10, 1.65, 3.18, 4.18, 5.18, 6.18, 7.18) if report else (
        0, 1, 2.30, 3.30, 4.30, 5.30, 6.30
    )
    width = 0.32
    error_style = {"ecolor": TEXT, "elinewidth": 1.15, "capthick": 1.15, "capsize": 3.5}
    if report:
        error_style.update(elinewidth=0.8, capthick=0.8, capsize=2)
    for metric, color, offset, label in (
        ("siebert_pct", RED, -0.18, "SiEBERT"),
        ("distilbert_pct", CORAL, 0.18, "DistilBERT SST-2"),
    ):
        ax.bar([center + offset for center in centers],
               [stats[policy][metric + "_mean"] for policy in POLICIES],
               yerr=[stats[policy][metric + "_sd"] for policy in POLICIES],
               width=width, color=color, error_kw=error_style, label=label, zorder=3)
    labels = [LABELS[policy] for policy in BASELINES]
    beta_label = "β={}" if report else "β = {}"
    labels += [beta_label.format(beta if report else beta.lstrip("0"))
               + ("*" if not report and policy in EXPLORATORY else "")
               for beta, policy in zip(BETAS, DPO)]
    ax.set(xlim=(-0.74, 7.75) if report else (-0.56, 6.87),
           ylim=(0, 100), ylabel="Positive sentiment probability (%)")
    ax.set_xticks(centers, labels)
    ax.yaxis.set_major_locator(FixedLocator(range(0, 101, 20)))
    ax.yaxis.labelpad = 6 if report else 12
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), borderaxespad=0, frameon=False,
              ncols=2, handlelength=1.25, columnspacing=1.65, fontsize=9 if report else 14)
    return figure


def export(figure, name, transparent=False):
    for suffix in ("svg", "pdf", "png"):
        figure.savefig(OUTPUT / f"{name}.{suffix}", facecolor="none" if transparent else BACKGROUND,
                       transparent=transparent, dpi=DPI)
    figure.savefig(OUTPUT / f"{name}_transparent.png", transparent=True, dpi=DPI)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="Export single-column report figures.")
    args = parser.parse_args()
    runs = load_runs()
    stats = aggregate(runs)
    check_report(stats, runs)
    check_paired(runs)
    write_stats(stats)
    set_style()
    if args.report:
        with plt.rc_context({"axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7}):
            export(reward_kl(stats, report=True), "reward_kl_report", transparent=True)
            export(reward_by_method(stats, report=True), "reward_by_method_report", transparent=True)
    else:
        export(reward_kl(stats), "reward_kl")
        export(reward_by_method(stats), "reward_by_method")


if __name__ == "__main__":
    main()
