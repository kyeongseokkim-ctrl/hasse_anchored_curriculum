#!/usr/bin/env python3
"""Plot continuous experiment trajectories from analysis CSV files."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib.pyplot as plt


METRICS = {
    "full": ("pair_acc_full", "Full pair accuracy"),
    "gap1": ("pair_acc_gap_1", "Gap-1 accuracy"),
}

EXPERIMENTS = {
    "01_2_hasse_after_warmup": {
        "trajectory": "01_2_hasse_after_warmup/analysis_outputs/anchor_step_trajectory.csv",
        "prefix": "anchor",
        "title": "Hasse anchor after random warm boot",
        "post_title": "Hasse anchor after switch",
        "labels": {
            "rnd_rnd": "Rnd -> Rnd",
            "rnd_hasse": "Rnd -> Hasse",
            "rnd_samernd": "Rnd -> SameRnd",
        },
        "styles": {
            "rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
            "rnd_hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
            "rnd_samernd": {"color": "#72B7B2", "linestyle": ":", "marker": "^"},
        },
    },
    "05_1_short_warmup_reinitialized_ablation": {
        "trajectory": "05_1_short_warmup_reinitialized_ablation/analysis_outputs/aux_step_trajectory.csv",
        "prefix": "aux",
        "title": "Auxiliary data after short warm boot",
        "post_title": "Auxiliary fine-tuning after switch",
        "labels": {
            "rnd_rnd": "Rnd -> Rnd",
            "rnd": "Hasse + Rnd",
            "ext": "Hasse + Ext",
            "unc": "Hasse + Unc",
            "mis": "Hasse + Mis",
        },
        "styles": {
            "rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
            "rnd": {"color": "#59A14F", "linestyle": "-", "marker": "o"},
            "ext": {"color": "#F28E2B", "linestyle": "-", "marker": "^"},
            "unc": {"color": "#B07AA1", "linestyle": "-", "marker": "D"},
            "mis": {"color": "#E15759", "linestyle": "-", "marker": "v"},
        },
    },
    "02_base_curriculum_ordering": {
        "trajectory": "02_base_curriculum_ordering/analysis_outputs/curriculum_step_trajectory.csv",
        "prefix": "curriculum",
        "title": "Late Hasse anchor in three-stage curricula",
        "post_title": "Final-stage curriculum after switch",
        "labels": {
            "rnd_rnd_rnd": "Rnd -> Rnd -> Rnd",
            "rnd_rnd_hasse": "Rnd -> Rnd -> Hasse",
            "ext_rnd_rnd": "Ext -> Rnd -> Rnd",
            "ext_rnd_hasse": "Ext -> Rnd -> Hasse",
        },
        "styles": {
            "rnd_rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
            "rnd_rnd_hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
            "ext_rnd_rnd": {"color": "#72B7B2", "linestyle": "--", "marker": "^"},
            "ext_rnd_hasse": {"color": "#F28E2B", "linestyle": "-", "marker": "D"},
        },
    },
    "05_2_long_warmup_reinitialized_ablation": {
        "trajectory": "05_2_long_warmup_reinitialized_ablation/analysis_outputs/aux_long_step_trajectory.csv",
        "prefix": "aux_long",
        "title": "Auxiliary data after longer warm boot",
        "post_title": "Long-warm-boot auxiliary fine-tuning",
        "labels": {
            "rnd_rnd": "Rnd -> Rnd -> Rnd",
            "rnd": "Rnd -> Rnd -> Hasse + Rnd",
            "ext": "Rnd -> Rnd -> Hasse + Ext",
            "unc": "Rnd -> Rnd -> Hasse + Unc",
            "mis": "Rnd -> Rnd -> Hasse + Mis",
        },
        "styles": {
            "rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
            "rnd": {"color": "#59A14F", "linestyle": "-", "marker": "o"},
            "ext": {"color": "#F28E2B", "linestyle": "-", "marker": "^"},
            "unc": {"color": "#B07AA1", "linestyle": "-", "marker": "D"},
            "mis": {"color": "#E15759", "linestyle": "-", "marker": "v"},
        },
    },
    "04_full_curriculum_with_hasse_aux": {
        "trajectory": "04_full_curriculum_with_hasse_aux/analysis_outputs/curriculum_aux_step_trajectory.csv",
        "prefix": "curriculum_aux",
        "title": "Auxiliary data after Ext-Rnd warm boot",
        "post_title": "Full-curriculum auxiliary fine-tuning",
        "labels": {
            "rnd_rnd": "Ext -> Rnd -> Rnd",
            "rnd": "Ext -> Rnd -> Hasse + Rnd",
            "ext": "Ext -> Rnd -> Hasse + Ext",
            "unc": "Ext -> Rnd -> Hasse + Unc",
            "mis": "Ext -> Rnd -> Hasse + Mis",
        },
        "styles": {
            "rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
            "rnd": {"color": "#59A14F", "linestyle": "-", "marker": "o"},
            "ext": {"color": "#F28E2B", "linestyle": "-", "marker": "^"},
            "unc": {"color": "#B07AA1", "linestyle": "-", "marker": "D"},
            "mis": {"color": "#E15759", "linestyle": "-", "marker": "v"},
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--data-seed",
        type=str,
        default="",
        help="Optional data seed filter, e.g. seed_42 or 42.",
    )
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--plot", choices=["trajectory", "postswitch", "both"], default="both")
    parser.add_argument(
        "--conditions",
        type=str,
        default="",
        help="Optional comma-separated condition filter, preserving experiment labels.",
    )
    parser.add_argument(
        "--eval-source",
        choices=["step", "full"],
        default="step",
        help=(
            "Use intermediate step evaluations or full held-out evaluations "
            "recorded at phase boundaries/endpoints."
        ),
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def normalize_seed(seed: str) -> str:
    seed = seed.strip()
    if seed and not seed.startswith("seed_"):
        return f"seed_{seed}"
    return seed


def filter_rows(rows: list[dict[str, str]], *, data_seed: str) -> list[dict[str, str]]:
    data_seed = normalize_seed(data_seed)
    if not data_seed:
        return rows
    return [row for row in rows if row.get("data_seed") == data_seed]


def filter_conditions(rows: list[dict[str, str]], conditions: str) -> list[dict[str, str]]:
    selected = {item.strip() for item in conditions.split(",") if item.strip()}
    if not selected:
        return rows
    return [row for row in rows if row.get("condition") in selected]


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def parse_int(value: str | None) -> int | None:
    if value is None or value == "":
        return None
    return int(float(value))


def post_phase_index(rows: list[dict[str, str]]) -> int | None:
    phase_indices = [
        phase
        for row in rows
        if row.get("event") == "step"
        for phase in [parse_int(row.get("phase_index"))]
        if phase is not None
    ]
    return max(phase_indices) if phase_indices else None


def phase_start_step(rows: list[dict[str, str]], phase_index: int) -> int | None:
    starts = [
        step
        for row in rows
        if row.get("event") == "phase_start_before_training"
        and parse_int(row.get("phase_index")) == phase_index
        for step in [parse_int(row.get("global_step"))]
        if step is not None
    ]
    return min(starts) if starts else None


def phase_boundaries(rows: list[dict[str, str]]) -> list[int]:
    boundaries = set()
    for row in rows:
        if row.get("event") != "phase_start_before_training":
            continue
        step = parse_int(row.get("global_step"))
        if step is not None and step > 0:
            boundaries.add(step)
    return sorted(boundaries)


def aggregate(
    rows: list[dict[str, str]],
    metric_key: str,
    *,
    postswitch: bool,
    eval_source: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped_by_run: dict[tuple[str, int, str, str], float] = {}
    target_phase = post_phase_index(rows) if postswitch else None
    switch_step = phase_start_step(rows, target_phase) if target_phase is not None else None

    for row in rows:
        if eval_source == "step":
            if row.get("event") != "step" and not (not postswitch and row.get("event") == "initial"):
                continue
        else:
            if row.get("event") == "step" or row.get("intermediate") == "True":
                continue
        if postswitch and parse_int(row.get("phase_index")) != target_phase:
            continue
        value = parse_float(row.get(metric_key))
        step = parse_int(row.get("global_step"))
        if value is None or step is None:
            continue
        if eval_source == "full":
            phase_index = parse_int(row.get("phase_index")) or 0
            event = row.get("event")
            if postswitch:
                if event == "phase_start_before_training":
                    step = 0
                elif event == "phase_end":
                    step = 1
                else:
                    continue
            else:
                if event == "initial":
                    step = 0
                elif event == "phase_start_before_training":
                    step = max(0, phase_index - 1)
                elif event == "phase_end":
                    step = phase_index
                else:
                    continue
        run_key = (
            row["condition"],
            step,
            row.get("data_seed", ""),
            row.get("train_seed") or row.get("seed", ""),
        )
        grouped_by_run[run_key] = value

    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for (condition, step, _data_seed, _train_seed), value in grouped_by_run.items():
        grouped[(condition, step)].append(value)

    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (condition, step), values in grouped.items():
        sd = stdev(values) if len(values) > 1 else 0.0
        se = sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
        out[condition].append(
            {
                "step": step,
                "mean": mean(values),
                "ci95": 1.96 * se,
                "n": len(values),
            }
        )
    for condition in out:
        out[condition].sort(key=lambda point: point["step"])
    return dict(out)


def write_summary_csv(
    data: dict[str, list[dict[str, Any]]],
    labels: dict[str, str],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["condition", "label", "step", "mean", "ci95", "n"],
        )
        writer.writeheader()
        for condition in sorted(data):
            for point in data[condition]:
                writer.writerow(
                    {
                        "condition": condition,
                        "label": labels.get(condition, condition),
                        "step": point["step"],
                        "mean": point["mean"],
                        "ci95": point["ci95"],
                        "n": point["n"],
                    }
                )


def plot_metric(
    rows: list[dict[str, str]],
    config: dict[str, Any],
    metric_short: str,
    metric_key: str,
    metric_label: str,
    output_dir: Path,
    formats: list[str],
    *,
    postswitch: bool,
    eval_source: str,
    dpi: int,
) -> None:
    data = aggregate(rows, metric_key, postswitch=postswitch, eval_source=eval_source)
    labels = config["labels"]
    styles = config["styles"]
    all_values = [point["mean"] for points in data.values() for point in points]

    fig, ax = plt.subplots(figsize=(5.4, 3.15))
    ordered_conditions = [condition for condition in labels if condition in data]
    ordered_conditions.extend(condition for condition in sorted(data) if condition not in labels)
    for condition in ordered_conditions:
        points = data[condition]
        xs = [point["step"] for point in points]
        ys = [point["mean"] for point in points]
        ci95 = [point["ci95"] for point in points]
        style = styles.get(condition, {"color": "0.25", "linestyle": "-", "marker": "o"})
        ax.plot(
            xs,
            ys,
            label=labels.get(condition, condition),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.05,
            marker=style["marker"],
            markersize=2.2,
            markeredgewidth=0.6,
            markevery=max(1, len(xs) // 8),
        )
        if any(ci > 0 for ci in ci95):
            lower = [y - ci for y, ci in zip(ys, ci95)]
            upper = [y + ci for y, ci in zip(ys, ci95)]
            ax.fill_between(xs, lower, upper, color=style["color"], alpha=0.055, linewidth=0)

    if not postswitch and eval_source == "step":
        for boundary in phase_boundaries(rows):
            ax.axvline(boundary, color="0.60", linestyle=":", linewidth=0.8)

    if eval_source == "full":
        ax.set_xlabel("Full-test evaluation point")
        if postswitch:
            steps = sorted({point["step"] for points in data.values() for point in points})
            ax.set_xticks(steps)
        else:
            max_step = max((point["step"] for points in data.values() for point in points), default=0)
            ax.set_xticks(list(range(max_step + 1)))
    else:
        ax.set_xlabel("Optimizer steps")
    ax.set_ylabel(metric_label)
    ax.set_title(config["post_title"] if postswitch else config["title"], fontsize=10)
    ax.grid(True, axis="y", color="0.88", linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8)
    legend_ncol = min(3, max(1, math.ceil(len(ordered_conditions) / 2)))
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=7,
        handlelength=2.2,
        ncol=legend_ncol,
    )

    if all_values:
        ymin = min(all_values)
        ymax = max(all_values)
        pad = max(0.003, (ymax - ymin) * 0.13)
        ylo = max(0.0, ymin - pad)
        yhi = min(1.0, ymax + pad)
        ax.set_ylim(ylo, yhi)
    if postswitch and data:
        min_step = min(point["step"] for points in data.values() for point in points)
        max_step = max(point["step"] for points in data.values() for point in points)
        pad = max(1.0, (max_step - min_step) * 0.02)
        ax.set_xlim(min_step - pad, max_step + pad)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "postswitch" if postswitch else "trajectory"
    basename = f"{config['prefix']}_{metric_short}_{suffix}"
    write_summary_csv(data, labels, output_dir / f"{basename}_summary.csv")
    for fmt in formats:
        out_path = output_dir / f"{basename}.{fmt}"
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        print(out_path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = EXPERIMENTS[args.experiment]
    trajectory = args.root / config["trajectory"]
    output_dir = args.output_dir or args.root / "figures" / args.experiment
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    rows = filter_conditions(filter_rows(read_rows(trajectory), data_seed=args.data_seed), args.conditions)
    if not rows:
        raise SystemExit(f"No rows left after filtering data_seed={args.data_seed!r}")

    plt.rcParams.update(
        {
            "font.size": 9,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    for metric_short, (metric_key, metric_label) in METRICS.items():
        if args.plot in {"trajectory", "both"}:
            plot_metric(
                rows,
                config,
                metric_short,
                metric_key,
                metric_label,
                output_dir,
                formats,
                postswitch=False,
                eval_source=args.eval_source,
                dpi=args.dpi,
            )
        if args.plot in {"postswitch", "both"}:
            plot_metric(
                rows,
                config,
                metric_short,
                metric_key,
                metric_label,
                output_dir,
                formats,
                postswitch=True,
                eval_source=args.eval_source,
                dpi=args.dpi,
            )


if __name__ == "__main__":
    main()
