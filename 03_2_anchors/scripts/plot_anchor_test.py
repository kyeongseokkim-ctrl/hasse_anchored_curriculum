#!/usr/bin/env python3
"""Plot Hasse-anchor control trajectories."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

METRICS = {
    "full": ("pair_acc_full", "Full pair accuracy"),
    "gap1": ("pair_acc_gap_1", "Gap-1 accuracy"),
}

AUX_ORDER = ["rnd", "ext", "unc", "mis"]
AUX_LABELS = {
    "rnd": "Rnd",
    "ext": "Ext",
    "unc": "Unc",
    "mis": "Mis",
}

METHOD_LABELS = {
    "hasse": "Hasse",
    "rnd": "Rnd",
    "smallgap": "SmallGap",
    "nonhasse_rnd": "NonHasseRnd",
    "nonhasse_smallgap": "NonHasseSmallGap",
}

METHOD_STYLES = {
    "hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
    "rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
    "smallgap": {"color": "#59A14F", "linestyle": "-.", "marker": "^"},
    "nonhasse_rnd": {"color": "#F28E2B", "linestyle": ":", "marker": "D"},
    "nonhasse_smallgap": {"color": "#B07AA1", "linestyle": (0, (3, 1, 1, 1)), "marker": "v"},
}
METHOD_ORDER = ["hasse", "rnd", "smallgap", "nonhasse_rnd", "nonhasse_smallgap"]
FINAL_MARKER_ORDER = ["nonhasse_smallgap", "nonhasse_rnd", "smallgap", "rnd", "hasse"]
METHOD_PATTERN = r"^(hasse|nonhasse_smallgap|nonhasse_rnd|smallgap|rnd)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=ROOT / "analysis_outputs" / "anchor_test_step_trajectory.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT.parent / "figures" / "03_2_anchors",
    )
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--plot", choices=["trajectory", "postswitch", "both"], default="both")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def phase_boundaries(df: pd.DataFrame) -> list[int]:
    starts = df.loc[df["event"] == "phase_start_before_training", "global_step"].dropna()
    return sorted({int(step) for step in starts if int(step) > 0})


def final_phase_start(df: pd.DataFrame) -> int:
    starts = df[df["event"] == "phase_start_before_training"].copy()
    starts["phase_index"] = starts["phase_index"].astype(int)
    final_phase = int(starts["phase_index"].max())
    final_starts = starts.loc[starts["phase_index"] == final_phase, "global_step"]
    if final_starts.empty:
        raise ValueError("Could not find final phase start in trajectory CSV.")
    return int(final_starts.min())


def summarize(df: pd.DataFrame, metric_key: str, *, postswitch: bool) -> pd.DataFrame:
    rows = df[df["event"] == "step"].copy()
    rows = rows[rows[metric_key].notna()]
    if postswitch:
        start = final_phase_start(df)
        rows = rows[rows["global_step"] >= start].copy()
        rows["plot_step"] = rows["global_step"].astype(int)
    else:
        rows["plot_step"] = rows["global_step"].astype(int)

    rows["aux"] = rows["condition"].str.replace(METHOD_PATTERN + r"_", "", regex=True)
    rows["method"] = rows["condition"].str.extract(METHOD_PATTERN + r"_", expand=False)
    grouped = (
        rows.groupby(["aux", "method", "plot_step"], as_index=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped["se"] = grouped["std"].fillna(0.0) / grouped["count"].map(math.sqrt)
    grouped["ci95"] = 1.96 * grouped["se"]
    return grouped


def append_final_results(summary: pd.DataFrame, results_path: Path, metric_key: str) -> pd.DataFrame:
    results = pd.read_csv(results_path)
    results["aux"] = results["condition"].str.replace(METHOD_PATTERN + r"_", "", regex=True)
    results["method"] = results["condition"].str.extract(METHOD_PATTERN, expand=False)
    grouped = (
        results.groupby(["aux", "method"], as_index=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped["se"] = grouped["std"].fillna(0.0) / grouped["count"].map(math.sqrt)
    grouped["ci95"] = 1.96 * grouped["se"]
    step_values = sorted(summary["plot_step"].unique())
    step_size = min((b - a for a, b in zip(step_values, step_values[1:]) if b > a), default=100)
    grouped["plot_step"] = max(step_values) + step_size
    return pd.concat([summary, grouped[summary.columns]], ignore_index=True)


def plot_metric(
    df: pd.DataFrame,
    metric_short: str,
    metric_key: str,
    metric_label: str,
    output_dir: Path,
    formats: list[str],
    *,
    postswitch: bool,
    dpi: int,
    show_legend: bool = True,
) -> None:
    summary = summarize(df, metric_key, postswitch=postswitch)
    boundaries = phase_boundaries(df)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=False, sharey=True)
    axes_flat = axes.ravel()
    all_values = summary["mean"].tolist()

    for ax, aux in zip(axes_flat, AUX_ORDER):
        panel = summary[summary["aux"] == aux]
        for method in METHOD_ORDER:
            data = panel[panel["method"] == method].sort_values("plot_step")
            if data.empty:
                continue
            style = METHOD_STYLES[method]
            xs = data["plot_step"].to_numpy()
            ys = data["mean"].to_numpy()
            ci95 = data["ci95"].to_numpy()
            ax.plot(
                xs,
                ys,
                label=METHOD_LABELS[method],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=0.95,
                marker=style["marker"],
                markersize=2.0,
                markeredgewidth=0.55,
                markevery=max(1, len(xs) // 7),
            )
            ax.fill_between(xs, ys - ci95, ys + ci95, color=style["color"], alpha=0.055, linewidth=0)

        if not postswitch:
            for boundary in boundaries:
                ax.axvline(boundary, color="0.62", linestyle=":", linewidth=0.75)
        ax.set_title(f"Aux = {AUX_LABELS[aux]}", fontsize=9)
        ax.grid(True, axis="y", color="0.88", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=7.5, labelleft=True)

    if all_values:
        ymin = min(all_values)
        ymax = max(all_values)
        pad = max(0.003, (ymax - ymin) * 0.13)
        for ax in axes_flat:
            ax.set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))

    for ax in axes_flat:
        ax.set_ylabel(metric_label, fontsize=8.5)
        ax.set_xlabel("Optimizer steps", fontsize=8.5)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )
    if not show_legend:
        handles = getattr(legend, "legend_handles", getattr(legend, "legendHandles", []))
        for handle in handles:
            handle.set_alpha(0.0)
        for text in legend.get_texts():
            text.set_alpha(0.0)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "postswitch" if postswitch else "trajectory"
    basename = f"anchor_test_{metric_short}_{suffix}"
    summary.to_csv(output_dir / f"{basename}_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"{basename}.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def plot_postswitch_combined(
    df: pd.DataFrame,
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
) -> None:
    summaries = {
        metric_short: summarize(df, metric_key, postswitch=True)
        for metric_short, (metric_key, _metric_label) in METRICS.items()
    }
    results_path = ROOT / "analysis_outputs" / "anchor_test_results.csv"
    summaries = {
        metric_short: append_final_results(summary, results_path, METRICS[metric_short][0])
        for metric_short, summary in summaries.items()
    }

    fig, axes = plt.subplots(
        len(AUX_ORDER),
        len(METRICS),
        figsize=(7.55, 8.25),
        sharex=False,
        sharey="col",
    )
    metric_items = list(METRICS.items())

    for row_idx, aux in enumerate(AUX_ORDER):
        for col_idx, (metric_short, (_metric_key, metric_label)) in enumerate(metric_items):
            ax = axes[row_idx, col_idx]
            summary = summaries[metric_short]
            panel = summary[summary["aux"] == aux]
            column_values = summary["mean"].tolist()
            final_points = {}

            for method in METHOD_ORDER:
                data = panel[panel["method"] == method].sort_values("plot_step")
                if data.empty:
                    continue
                style = METHOD_STYLES[method]
                xs = data["plot_step"].to_numpy()
                ys = data["mean"].to_numpy()
                ci95 = data["ci95"].to_numpy()
                final_x = summary["plot_step"].max()
                final_point = None
                if len(xs) and xs[-1] == final_x:
                    final_point = (xs[-1], ys[-1])
                    final_points[method] = final_point
                    xs_line = xs[:-1]
                    ys_line = ys[:-1]
                    ci95_line = ci95[:-1]
                else:
                    xs_line = xs
                    ys_line = ys
                    ci95_line = ci95
                ax.plot(
                    xs_line,
                    ys_line,
                    label=METHOD_LABELS[method],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=0.9,
                    marker=style["marker"],
                    markersize=2.0,
                    markeredgewidth=0.55,
                    markevery=max(1, len(xs_line) // 7),
                )
                ax.fill_between(
                    xs_line,
                    ys_line - ci95_line,
                    ys_line + ci95_line,
                    color=style["color"],
                    alpha=0.05,
                    linewidth=0,
                )

            for marker_idx, method in enumerate(FINAL_MARKER_ORDER):
                final_point = final_points.get(method)
                if final_point is not None:
                    style = METHOD_STYLES[method]
                    ax.scatter(
                        [final_point[0]],
                        [final_point[1]],
                        marker="X",
                        s=22,
                        color=style["color"],
                        edgecolors="white",
                        linewidths=0.35,
                        zorder=5 + marker_idx,
                    )

            if row_idx == 0:
                ax.set_title(metric_label, fontsize=8.8)
            if col_idx == 0:
                ax.text(
                    -0.24,
                    0.5,
                    f"Aux = {AUX_LABELS[aux]}",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontsize=8.5,
                )
            if row_idx == len(AUX_ORDER) - 1:
                ax.set_xlabel("Optimizer steps after switch", fontsize=8.5)
            final_x = summary["plot_step"].max()
            ax.axvline(final_x, color="0.45", linestyle=":", linewidth=0.75, zorder=0)
            ax.text(
                final_x,
                0.98,
                "final",
                rotation=90,
                va="top",
                ha="right",
                color="0.35",
                fontsize=6.8,
                transform=ax.get_xaxis_transform(),
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.65, "pad": 0.2},
            )
            ax.grid(True, axis="y", color="0.88", linewidth=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=7.3, labelleft=True)

            if column_values:
                ymin = min(column_values)
                ymax = max(column_values)
                pad = max(0.003, (ymax - ymin) * 0.13)
                ax.set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=2.0,
    )
    fig.tight_layout(rect=(0.075, 0.055, 1, 1), h_pad=0.95, w_pad=1.6)

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric_short, summary in summaries.items():
        summary.to_csv(output_dir / f"anchor_test_{metric_short}_postswitch_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"anchor_test_postswitch_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    formats = [item.strip() for item in args.formats.split(",") if item.strip()]
    df = pd.read_csv(args.trajectory)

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
                df,
                metric_short,
                metric_key,
                metric_label,
                args.output_dir,
                formats,
                postswitch=False,
                dpi=args.dpi,
            )
        if args.plot in {"postswitch", "both"}:
            plot_metric(
                df,
                metric_short,
                metric_key,
                metric_label,
                args.output_dir,
                formats,
                postswitch=True,
                dpi=args.dpi,
                show_legend=False,
            )
    if args.plot in {"postswitch", "both"}:
        plot_postswitch_combined(df, args.output_dir, formats, dpi=args.dpi)


if __name__ == "__main__":
    main()
