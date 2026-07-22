#!/usr/bin/env python3
"""Plot continuous anchor trajectories in a paper-friendly style."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

METRICS = {
    "full": ("pair_acc_full", "Full pair accuracy"),
    "gap1": ("pair_acc_gap_1", "Gap-1 accuracy"),
}

LABELS = {
    "rnd_rnd": "Rnd -> Rnd",
    "rnd_hasse": "Rnd -> Hasse",
    "rnd_samernd": "Rnd -> SameRnd",
}

STYLES = {
    "rnd_rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
    "rnd_hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
    "rnd_samernd": {"color": "#72B7B2", "linestyle": ":", "marker": "^"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=ROOT / "analysis_outputs" / "anchor_step_trajectory.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "figures" / "01_2_hasse_after_warmup")
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument(
        "--plot",
        choices=["trajectory", "postswitch", "both"],
        default="both",
        help="Which paper figures to write.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def aggregate(
    rows: list[dict[str, str]],
    metric_key: str,
    *,
    postswitch: bool,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    events: dict[tuple[str, int], set[str]] = defaultdict(set)
    phases: dict[tuple[str, int], set[str]] = defaultdict(set)
    boundaries = phase_boundaries(rows)
    switch_step = boundaries[0] if boundaries else None

    for row in rows:
        event = row.get("event")
        if event != "step" and not (postswitch and event == "phase_end"):
            continue
        if postswitch and row.get("phase_index") != "2":
            continue
        value = parse_float(row.get(metric_key))
        if value is None:
            continue
        condition = row["condition"]
        step = int(float(row["global_step"]))
        if postswitch:
            if switch_step is None:
                continue
            step -= switch_step
        key = (condition, step)
        grouped[key].append(value)
        events[key].add(event or "")
        phases[key].add(row.get("phase", ""))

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
                "events": events[(condition, step)],
                "phases": phases[(condition, step)],
            }
        )

    for condition in out:
        out[condition].sort(key=lambda row: row["step"])
    return dict(out)


def phase_boundaries(rows: list[dict[str, str]]) -> list[int]:
    boundaries = set()
    for row in rows:
        if row.get("event") == "phase_start_before_training":
            boundaries.add(int(float(row["global_step"])))
    return sorted(boundaries)


def plot_metric(
    rows: list[dict[str, str]],
    metric_label: str,
    metric_short_name: str,
    metric_key: str,
    output_dir: Path,
    formats: list[str],
    *,
    postswitch: bool,
    dpi: int,
) -> None:
    data = aggregate(rows, metric_key, postswitch=postswitch)
    boundaries = phase_boundaries(rows)
    all_values = [
        point["mean"]
        for points in data.values()
        for point in points
    ]

    fig, ax = plt.subplots(figsize=(5.2, 3.1))
    for condition in sorted(data):
        points = data[condition]
        xs = [point["step"] for point in points]
        ys = [point["mean"] for point in points]
        ci95 = [point["ci95"] for point in points]
        style = STYLES.get(condition, {"color": "0.2", "linestyle": "-", "marker": "o"})
        ax.plot(
            xs,
            ys,
            label=LABELS.get(condition, condition),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=1.15,
            marker=style["marker"],
            markersize=2.6,
            markeredgewidth=0.7,
            markevery=max(1, len(xs) // 9),
        )
        if any(ci > 0 for ci in ci95):
            lower = [y - ci for y, ci in zip(ys, ci95)]
            upper = [y + ci for y, ci in zip(ys, ci95)]
            ax.fill_between(xs, lower, upper, color=style["color"], alpha=0.06, linewidth=0)

    if not postswitch:
        for boundary in boundaries:
            ax.axvline(boundary, color="0.55", linestyle=":", linewidth=0.85)
            ax.text(
                boundary,
                0.02,
                "switch",
                rotation=90,
                va="bottom",
                ha="right",
                color="0.35",
                fontsize=7,
                transform=ax.get_xaxis_transform(),
            )

    ax.set_xlabel("Optimizer steps after switch" if postswitch else "Optimizer steps")
    ax.set_ylabel(metric_label)
    title = "Anchor fine-tuning after switch" if postswitch else "Anchor training trajectory"
    ax.set_title(title, fontsize=10)
    ax.grid(True, axis="y", color="0.88", linewidth=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=8,
        handlelength=2.3,
        ncol=min(3, max(1, len(data))),
    )

    if all_values:
        ymin = min(all_values)
        ymax = max(all_values)
        pad = max(0.003, (ymax - ymin) * 0.12)
        ylo = max(0.0, ymin - pad)
        yhi = min(1.0, ymax + pad)
        ax.set_ylim(ylo, yhi)
    if postswitch:
        ax.set_xlim(left=0)

    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "postswitch" if postswitch else "trajectory"
    csv_path = output_dir / f"anchor_{metric_short_name}_{suffix}_summary.csv"
    write_summary_csv(data, csv_path)
    for fmt in formats:
        path = output_dir / f"anchor_{metric_short_name}_{suffix}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def write_summary_csv(data: dict[str, list[dict[str, Any]]], path: Path) -> None:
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
                        "label": LABELS.get(condition, condition),
                        "step": point["step"],
                        "mean": point["mean"],
                        "ci95": point["ci95"],
                        "n": point["n"],
                    }
                )


def main() -> None:
    args = parse_args()
    rows = read_rows(args.trajectory)
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    for metric_short_name, (metric_key, metric_label) in METRICS.items():
        if args.plot in {"trajectory", "both"}:
            plot_metric(
                rows,
                metric_label,
                metric_short_name,
                metric_key,
                args.output_dir,
                formats,
                postswitch=False,
                dpi=args.dpi,
            )
        if args.plot in {"postswitch", "both"}:
            plot_metric(
                rows,
                metric_label,
                metric_short_name,
                metric_key,
                args.output_dir,
                formats,
                postswitch=True,
                dpi=args.dpi,
            )


if __name__ == "__main__":
    main()
