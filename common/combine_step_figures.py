#!/usr/bin/env python3
"""Combine trajectory and post-switch step plots into one 2x2 figure."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_step_trajectories import EXPERIMENTS, phase_boundaries, read_rows  # noqa: E402


PANEL_SPECS = [
    ("full", "trajectory", "Full trajectory", "Full pair accuracy"),
    ("gap1", "trajectory", "Gap1 trajectory", "Gap-1 accuracy"),
    ("full", "postswitch", "Full after switch", "Full pair accuracy"),
    ("gap1", "postswitch", "Gap1 after switch", "Gap-1 accuracy"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def read_summary(path: Path) -> dict[str, list[dict[str, float | str]]]:
    grouped: dict[str, list[dict[str, float | str]]] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["condition"], []).append(
                {
                    "step": float(row["step"]),
                    "mean": float(row["mean"]),
                    "ci95": float(row["ci95"]),
                    "label": row["label"],
                }
            )
    for points in grouped.values():
        points.sort(key=lambda point: point["step"])
    return grouped


def plot_panel(
    ax: plt.Axes,
    data: dict[str, list[dict[str, float | str]]],
    config: dict,
    *,
    title: str,
    ylabel: str,
    postswitch: bool,
    boundaries: list[int],
) -> None:
    labels = config["labels"]
    styles = config["styles"]
    ordered = [condition for condition in labels if condition in data]
    ordered.extend(condition for condition in sorted(data) if condition not in labels)

    values: list[float] = []
    for condition in ordered:
        points = data[condition]
        xs = [float(point["step"]) for point in points]
        ys = [float(point["mean"]) for point in points]
        ci95 = [float(point["ci95"]) for point in points]
        values.extend(ys)
        style = styles.get(condition, {"color": "0.25", "linestyle": "-", "marker": "o"})
        ax.plot(
            xs,
            ys,
            label=labels.get(condition, condition),
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.72,
            marker=style["marker"],
            markersize=1.55,
            markeredgewidth=0.4,
            markevery=max(1, len(xs) // 7),
        )
        if any(ci > 0 for ci in ci95):
            ax.fill_between(
                xs,
                [y - ci for y, ci in zip(ys, ci95)],
                [y + ci for y, ci in zip(ys, ci95)],
                color=style["color"],
                alpha=0.05,
                linewidth=0,
            )

    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9.2)
    if not postswitch:
        for boundary in boundaries:
            ax.axvline(boundary, color="0.60", linestyle=":", linewidth=0.5)
    ax.grid(True, axis="y", color="0.88", linewidth=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(axis="x", labelsize=7.5, width=0.65, length=3.0)
    ax.tick_params(axis="y", labelsize=8.2, width=0.65, length=3.0)
    if postswitch and data:
        all_steps = [float(point["step"]) for points in data.values() for point in points]
        min_step, max_step = min(all_steps), max(all_steps)
        pad = max(1.0, (max_step - min_step) * 0.02)
        ax.set_xlim(min_step - pad, max_step + pad)
    if values:
        ymin, ymax = min(values), max(values)
        pad = max(0.003, (ymax - ymin) * 0.12)
        ax.set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))


def main() -> None:
    args = parse_args()
    config = EXPERIMENTS[args.experiment]
    out_dir = args.output_dir or args.root / "figures" / args.experiment
    prefix = config["prefix"]
    boundaries = phase_boundaries(read_rows(args.root / config["trajectory"]))

    plt.rcParams.update(
        {
            "font.size": 8.5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.65), sharex=False)
    for ax, (metric, suffix, title, ylabel) in zip(axes.flat, PANEL_SPECS):
        path = out_dir / f"{prefix}_{metric}_{suffix}_summary.csv"
        data = read_summary(path)
        plot_panel(
            ax,
            data,
            config,
            title=title,
            ylabel=ylabel,
            postswitch=suffix == "postswitch",
            boundaries=boundaries,
        )

    axes[0, 0].set_xlabel("")
    axes[0, 1].set_xlabel("")
    axes[1, 0].set_xlabel("Optimizer steps")
    axes[1, 1].set_xlabel("Optimizer steps")
    axes[0, 0].set_xlabel("Optimizer steps")
    axes[0, 1].set_xlabel("Optimizer steps")

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    ncol = min(2, max(1, len(legend_labels)))
    fig.legend(handles, legend_labels, loc="lower center", ncol=ncol, fontsize=7.5, handlelength=2.1)
    fig.tight_layout(rect=(0, 0.08, 1, 1), h_pad=1.0, w_pad=1.6)

    for fmt in [item.strip() for item in args.formats.split(",") if item.strip()]:
        out_path = out_dir / f"{prefix}_combined.{fmt}"
        fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
        print(out_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
