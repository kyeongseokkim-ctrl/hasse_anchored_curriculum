#!/usr/bin/env python3
"""Plot no-curriculum diagnostic trajectories in the anchor-figure style."""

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
    "rnd": "Rnd",
    "hasse": "Hasse",
}

STYLES = {
    "rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
    "hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=ROOT / "analysis_outputs" / "no_curriculum_step_trajectory.csv",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "analysis_outputs" / "no_curriculum_results.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT.parent / "figures" / "01_1_hasse_from_scratch")
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def aggregate(rows: list[dict[str, str]], metric_key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[tuple[str, int], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("event") not in {"initial", "step"}:
            continue
        value = parse_float(row.get(metric_key))
        if value is None:
            continue
        condition = row["condition"]
        step = int(float(row["global_step"]))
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


def append_final_results(
    data: dict[str, list[dict[str, Any]]],
    results_rows: list[dict[str, str]],
    metric_key: str,
) -> dict[str, list[dict[str, Any]]]:
    if not data:
        return data
    all_steps = sorted({point["step"] for points in data.values() for point in points})
    step_size = min((b - a for a, b in zip(all_steps, all_steps[1:]) if b > a), default=100)
    final_step = max(all_steps) + step_size

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in results_rows:
        value = parse_float(row.get(metric_key))
        if value is None:
            continue
        grouped[row["condition"]].append(value)

    out = {condition: [dict(point) for point in points] for condition, points in data.items()}
    for condition, values in grouped.items():
        sd = stdev(values) if len(values) > 1 else 0.0
        se = sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
        out.setdefault(condition, []).append(
            {
                "step": final_step,
                "mean": mean(values),
                "ci95": 1.96 * se,
                "n": len(values),
                "final": True,
            }
        )
    for condition in out:
        out[condition].sort(key=lambda point: point["step"])
    return out


def write_summary_csv(data: dict[str, list[dict[str, Any]]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["condition", "label", "step", "mean", "ci95", "n"])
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


def style_axis(ax: plt.Axes, values: list[float]) -> None:
    ax.grid(True, axis="y", color="0.88", linewidth=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="x", labelsize=7.5, width=0.65, length=3.0)
    ax.tick_params(axis="y", labelsize=8.2, width=0.65, length=3.0)
    if values:
        ymin, ymax = min(values), max(values)
        yrange = ymax - ymin
        lower_pad = max(0.004, yrange * 0.08)
        upper_pad = max(0.008, yrange * 0.18)
        ax.set_ylim(max(0.0, ymin - lower_pad), min(1.0, ymax + upper_pad))


def plot_panel(ax: plt.Axes, data: dict[str, list[dict[str, Any]]], *, title: str, ylabel: str) -> None:
    values: list[float] = []
    final_step = max((point["step"] for points in data.values() for point in points), default=None)
    for condition in ["rnd", "hasse"]:
        if condition not in data:
            continue
        points = data[condition]
        xs = [point["step"] for point in points]
        ys = [point["mean"] for point in points]
        ci95 = [point["ci95"] for point in points]
        values.extend(ys)
        final_point = points[-1] if points and points[-1].get("final") else None
        line_points = points[:-1] if final_point else points
        xs_line = [point["step"] for point in line_points]
        ys_line = [point["mean"] for point in line_points]
        ci95_line = [point["ci95"] for point in line_points]
        style = STYLES[condition]
        ax.plot(
            xs_line,
            ys_line,
            label=LABELS[condition],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.8,
            marker=style["marker"],
            markersize=1.7,
            markeredgewidth=0.45,
            markevery=max(1, len(xs_line) // 7),
        )
        if any(ci > 0 for ci in ci95_line):
            ax.fill_between(
                xs_line,
                [y - ci for y, ci in zip(ys_line, ci95_line)],
                [y + ci for y, ci in zip(ys_line, ci95_line)],
                color=style["color"],
                alpha=0.05,
                linewidth=0,
            )
        if final_point is not None:
            ax.scatter(
                [final_point["step"]],
                [final_point["mean"]],
                color=style["color"],
                marker="X",
                s=22,
                edgecolors="white",
                linewidths=0.35,
                zorder=5,
            )
    if final_step is not None:
        ax.axvline(final_step, color="0.58", linestyle=":", linewidth=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("Optimizer steps", fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=9.2)
    style_axis(ax, values)
    if final_step is not None:
        y0, y1 = ax.get_ylim()
        ax.text(
            final_step,
            y1,
            " final",
            rotation=90,
            va="top",
            ha="left",
            fontsize=6.6,
            color="0.36",
        )


def save_individual(
    data: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    formats: list[str],
    *,
    metric_short_name: str,
    metric_label: str,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.72))
    plot_panel(ax, data, title="No-curriculum training trajectory", ylabel=metric_label)
    ax.legend(frameon=False, loc="lower right", fontsize=8, handlelength=2.3)
    fig.tight_layout()
    write_summary_csv(data, output_dir / f"no_curriculum_{metric_short_name}_trajectory_summary.csv")
    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = output_dir / f"no_curriculum_{metric_short_name}_trajectory.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def save_combined(
    metric_data: dict[str, dict[str, list[dict[str, Any]]]],
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.06), sharex=False)
    for ax, metric_short_name in zip(axes, ["full", "gap1"]):
        _, metric_label = METRICS[metric_short_name]
        title = "Full trajectory" if metric_short_name == "full" else "Gap1 trajectory"
        plot_panel(ax, metric_data[metric_short_name], title=title, ylabel=metric_label)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, fontsize=7.8, handlelength=2.1)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=1.7)
    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        path = output_dir / f"no_curriculum_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = read_rows(args.trajectory)
    results_rows = read_rows(args.results)
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    metric_data = {}
    for metric_short_name, (metric_key, metric_label) in METRICS.items():
        data = aggregate(rows, metric_key)
        data = append_final_results(data, results_rows, metric_key)
        metric_data[metric_short_name] = data
        save_individual(
            data,
            args.output_dir,
            formats,
            metric_short_name=metric_short_name,
            metric_label=metric_label,
            dpi=args.dpi,
        )
    save_combined(metric_data, args.output_dir, formats, dpi=args.dpi)


if __name__ == "__main__":
    main()
