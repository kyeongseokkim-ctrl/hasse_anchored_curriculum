#!/usr/bin/env python3
"""Plot no-anchor auxiliary final-stage trajectories.

The experiment compares three final-stage backbones after the same Ext->Rnd
warm-up: Hasse+Aux, Rnd+Aux, and Aux-only.  Intermediate points are averaged on
the logged step grid, while final evaluations are appended as separate markers.
"""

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

METHOD_ORDER = ["hasse", "rnd", "aux"]
METHOD_LABELS = {
    "hasse": "Hasse + Aux",
    "rnd": "Rnd + Aux",
    "aux": "Aux only",
}

METHOD_STYLES = {
    "hasse": {"color": "#E45756", "linestyle": "-", "marker": "o"},
    "rnd": {"color": "#4C78A8", "linestyle": "--", "marker": "s"},
    "aux": {"color": "#54A24B", "linestyle": "-.", "marker": "^"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=ROOT / "analysis_outputs" / "no_anchor_step_trajectory.csv",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "analysis_outputs" / "no_anchor_results.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT.parent / "figures" / "03_1_aux_only_continuation",
    )
    parser.add_argument(
        "--plot",
        choices=["postswitch", "aux-trajectory", "aux-late", "aux-late-inset", "both"],
        default="postswitch",
    )
    parser.add_argument(
        "--late-min-step",
        type=int,
        default=1200,
        help="Minimum global step shown by the late Aux-only trajectory plot.",
    )
    parser.add_argument("--formats", type=str, default="pdf,png")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def final_phase_start(df: pd.DataFrame) -> int:
    starts = df[df["event"] == "phase_start_before_training"].copy()
    starts["phase_index"] = starts["phase_index"].astype(int)
    final_phase = int(starts["phase_index"].max())
    final_starts = starts.loc[starts["phase_index"] == final_phase, "global_step"]
    if final_starts.empty:
        raise ValueError("Could not find final phase start in trajectory CSV.")
    return int(final_starts.min())


def summarize(df: pd.DataFrame, metric_key: str) -> pd.DataFrame:
    rows = df[df["event"] == "step"].copy()
    rows = rows[rows[metric_key].notna()]
    rows = rows[rows["global_step"] >= final_phase_start(df)].copy()
    rows["plot_step"] = rows["global_step"].astype(int)
    rows["aux"] = rows["condition"].str.replace(r"^(hasse|rnd|aux)_", "", regex=True)
    rows["method"] = rows["condition"].str.extract(r"^(hasse|rnd|aux)", expand=False)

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
    results["aux"] = results["condition"].str.replace(r"^(hasse|rnd|aux)_", "", regex=True)
    results["method"] = results["condition"].str.extract(r"^(hasse|rnd|aux)", expand=False)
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


def phase_boundaries(df: pd.DataFrame) -> list[int]:
    starts = df.loc[df["event"] == "phase_start_before_training", "global_step"].dropna()
    return sorted({int(step) for step in starts if int(step) > 0})


def summarize_aux_trajectory(df: pd.DataFrame, metric_key: str) -> pd.DataFrame:
    rows = df[(df["event"] == "step") & (df["condition"].str.startswith("aux_"))].copy()
    rows = rows[rows[metric_key].notna()]
    rows["plot_step"] = rows["global_step"].astype(int)
    rows["aux"] = rows["condition"].str.replace("aux_", "", regex=False)
    grouped = (
        rows.groupby(["aux", "plot_step"], as_index=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped["se"] = grouped["std"].fillna(0.0) / grouped["count"].map(math.sqrt)
    grouped["ci95"] = 1.96 * grouped["se"]
    return grouped


def append_aux_final_results(summary: pd.DataFrame, results_path: Path, metric_key: str) -> pd.DataFrame:
    results = pd.read_csv(results_path)
    results = results[results["condition"].str.startswith("aux_")].copy()
    results["aux"] = results["condition"].str.replace("aux_", "", regex=False)
    grouped = (
        results.groupby(["aux"], as_index=False)[metric_key]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    grouped["se"] = grouped["std"].fillna(0.0) / grouped["count"].map(math.sqrt)
    grouped["ci95"] = 1.96 * grouped["se"]
    step_values = sorted(summary["plot_step"].unique())
    step_size = min((b - a for a, b in zip(step_values, step_values[1:]) if b > a), default=100)
    grouped["plot_step"] = max(step_values) + step_size
    return pd.concat([summary, grouped[summary.columns]], ignore_index=True)


AUX_TRAJECTORY_STYLES = {
    "rnd": {"color": "#4C78A8", "linestyle": "-", "marker": "o"},
    "ext": {"color": "#E45756", "linestyle": "--", "marker": "s"},
    "unc": {"color": "#54A24B", "linestyle": "-.", "marker": "^"},
    "mis": {"color": "#B279A2", "linestyle": ":", "marker": "D"},
}


def plot_aux_trajectory(
    df: pd.DataFrame,
    results_path: Path,
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
    min_step: int | None = None,
    suffix: str = "trajectory",
    focus_non_mis_ylim: bool = False,
) -> None:
    summaries = {
        metric_short: append_aux_final_results(
            summarize_aux_trajectory(df, metric_key), results_path, metric_key
        )
        for metric_short, (metric_key, _metric_label) in METRICS.items()
    }
    if min_step is not None:
        summaries = {
            metric_short: summary[summary["plot_step"] >= min_step].copy()
            for metric_short, summary in summaries.items()
        }
    boundaries = [
        boundary
        for boundary in phase_boundaries(df)
        if min_step is None or boundary >= min_step
    ]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.3, 2.85), sharex=True)
    metric_items = list(METRICS.items())
    if len(metric_items) == 1:
        axes = [axes]

    for ax, (metric_short, (_metric_key, metric_label)) in zip(axes, metric_items):
        summary = summaries[metric_short]
        final_x = summary["plot_step"].max()
        clipped_final_points: list[tuple[str, float, float]] = []
        for aux in AUX_ORDER:
            data = summary[summary["aux"] == aux].sort_values("plot_step")
            if data.empty:
                continue
            style = AUX_TRAJECTORY_STYLES[aux]
            xs = data["plot_step"].to_numpy()
            ys = data["mean"].to_numpy()
            ci95 = data["ci95"].to_numpy()
            final_point = None
            if len(xs) and xs[-1] == final_x:
                final_point = (xs[-1], ys[-1])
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
                label=AUX_LABELS[aux],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=0.9,
                marker=style["marker"],
                markersize=1.9,
                markeredgewidth=0.5,
                markevery=max(1, len(xs_line) // 8),
            )
            ax.fill_between(
                xs_line,
                ys_line - ci95_line,
                ys_line + ci95_line,
                color=style["color"],
                alpha=0.045,
                linewidth=0,
            )
            if final_point is not None:
                ax.scatter(
                    [final_point[0]],
                    [final_point[1]],
                    color=style["color"],
                    marker="X",
                    s=34,
                    linewidths=0.6,
                    zorder=4,
                )
                clipped_final_points.append((aux, final_point[0], final_point[1]))

        if focus_non_mis_ylim:
            focus = summary[summary["aux"] != "mis"].copy()
            if not focus.empty:
                ymin = (focus["mean"] - focus["ci95"]).min()
                ymax = (focus["mean"] + focus["ci95"]).max()
                pad = max(0.002, (ymax - ymin) * 0.18)
                ax.set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))

            y_min, y_max = ax.get_ylim()
            y_span = y_max - y_min
            has_clipped = False
            for aux, x_val, y_val in clipped_final_points:
                if y_val >= y_min:
                    continue
                has_clipped = True
                style = AUX_TRAJECTORY_STYLES[aux]
                clipped_y = y_min + 0.045 * y_span
                ax.scatter(
                    [x_val],
                    [clipped_y],
                    color=style["color"],
                    marker="X",
                    s=34,
                    linewidths=0.6,
                    zorder=5,
                    clip_on=False,
                )
                ax.text(
                    x_val + 10,
                    clipped_y,
                    f"{y_val:.3f}",
                    color=style["color"],
                    fontsize=6.7,
                    va="center",
                    ha="left",
                    clip_on=False,
                )
            if has_clipped:
                xs = [-0.020, -0.014, -0.008, -0.002, 0.004, 0.010, 0.016]
                ys = [0.030, 0.048, 0.030, 0.048, 0.030, 0.048, 0.030]
                ax.plot(
                    xs,
                    ys,
                    transform=ax.transAxes,
                    color="0.18",
                    linewidth=1.0,
                    solid_capstyle="round",
                    clip_on=False,
                    zorder=6,
                )

        for boundary in boundaries:
            ax.axvline(boundary, color="0.68", linestyle=":", linewidth=0.75)
        ax.axvline(final_x, color="0.58", linestyle=":", linewidth=0.8)
        y0, y1 = ax.get_ylim()
        ax.text(
            final_x,
            y1,
            " final",
            rotation=90,
            va="top",
            ha="left",
            fontsize=6.6,
            color="0.36",
        )
        ax.set_ylabel(metric_label, fontsize=8)
        ax.set_xlabel("Optimizer steps", fontsize=8)
        ax.grid(True, axis="y", color="0.88", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=7.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric_short, summary in summaries.items():
        summary.to_csv(output_dir / f"no_anchor_aux_{metric_short}_{suffix}_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"no_anchor_aux_{suffix}_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def plot_aux_late_broken_axis(
    df: pd.DataFrame,
    results_path: Path,
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
    min_step: int,
) -> None:
    summaries = {
        metric_short: append_aux_final_results(
            summarize_aux_trajectory(df, metric_key), results_path, metric_key
        )
        for metric_short, (metric_key, _metric_label) in METRICS.items()
    }
    summaries = {
        metric_short: summary[summary["plot_step"] >= min_step].copy()
        for metric_short, summary in summaries.items()
    }
    boundaries = [boundary for boundary in phase_boundaries(df) if boundary >= min_step]

    fig, axes = plt.subplots(
        2,
        len(METRICS),
        figsize=(7.35, 3.95),
        sharex="col",
        gridspec_kw={"height_ratios": [3.0, 1.15], "hspace": 0.08, "wspace": 0.32},
    )
    metric_items = list(METRICS.items())

    for col_idx, (metric_short, (_metric_key, metric_label)) in enumerate(metric_items):
        ax_top = axes[0, col_idx]
        ax_bottom = axes[1, col_idx]
        summary = summaries[metric_short]
        final_x = summary["plot_step"].max()

        focus = summary[summary["aux"] != "mis"].copy()
        upper_min = (focus["mean"] - focus["ci95"]).min()
        upper_max = (focus["mean"] + focus["ci95"]).max()
        upper_pad = max(0.002, (upper_max - upper_min) * 0.18)
        upper_ylim = (max(0.0, upper_min - upper_pad), min(1.0, upper_max + upper_pad))

        low = summary[(summary["aux"] == "mis") & (summary["mean"] < upper_ylim[0])].copy()
        if low.empty:
            lower_ylim = upper_ylim
        else:
            lower_min = (low["mean"] - low["ci95"]).min()
            lower_max = (low["mean"] + low["ci95"]).max()
            lower_pad = max(0.006, (lower_max - lower_min) * 0.18)
            lower_ylim = (max(0.0, lower_min - lower_pad), min(1.0, lower_max + lower_pad))

        for aux in AUX_ORDER:
            data = summary[summary["aux"] == aux].sort_values("plot_step")
            if data.empty:
                continue
            style = AUX_TRAJECTORY_STYLES[aux]
            xs = data["plot_step"].to_numpy()
            ys = data["mean"].to_numpy()
            ci95 = data["ci95"].to_numpy()
            final_point = None
            if len(xs) and xs[-1] == final_x:
                final_point = (xs[-1], ys[-1])
                xs_line = xs[:-1]
                ys_line = ys[:-1]
                ci95_line = ci95[:-1]
            else:
                xs_line = xs
                ys_line = ys
                ci95_line = ci95

            for ax in (ax_top, ax_bottom):
                ax.plot(
                    xs_line,
                    ys_line,
                    label=AUX_LABELS[aux],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    linewidth=0.9,
                    marker=style["marker"],
                    markersize=1.9,
                    markeredgewidth=0.5,
                    markevery=max(1, len(xs_line) // 5),
                )
                ax.fill_between(
                    xs_line,
                    ys_line - ci95_line,
                    ys_line + ci95_line,
                    color=style["color"],
                    alpha=0.045,
                    linewidth=0,
                )
                if final_point is not None:
                    ax.scatter(
                        [final_point[0]],
                        [final_point[1]],
                        color=style["color"],
                        marker="X",
                        s=34,
                        linewidths=0.6,
                        zorder=4,
                    )

        ax_top.set_ylim(*upper_ylim)
        ax_bottom.set_ylim(*lower_ylim)

        for ax in (ax_top, ax_bottom):
            for boundary in boundaries:
                ax.axvline(boundary, color="0.68", linestyle=":", linewidth=0.75)
            ax.axvline(final_x, color="0.58", linestyle=":", linewidth=0.8)
            ax.grid(True, axis="y", color="0.88", linewidth=0.5)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=7.3)

        ax_top.spines["bottom"].set_visible(False)
        ax_bottom.spines["top"].set_visible(False)
        ax_top.tick_params(labelbottom=False, bottom=False)
        ax_bottom.set_xlabel("Optimizer steps", fontsize=8)
        ax_top.set_ylabel(metric_label, fontsize=8)

        y0, y1 = ax_top.get_ylim()
        ax_top.text(
            final_x,
            y1,
            " final",
            rotation=90,
            va="top",
            ha="left",
            fontsize=6.6,
            color="0.36",
        )

        # Draw axis-break marks on both sides of each panel.
        d = 0.011
        kwargs = dict(color="0.15", clip_on=False, linewidth=0.9)
        ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
        ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kwargs)
        ax_bottom.plot((-d, +d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)
        ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.03),
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.98, bottom=0.22, wspace=0.32, hspace=0.08)

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric_short, summary in summaries.items():
        summary.to_csv(output_dir / f"no_anchor_aux_{metric_short}_late_trajectory_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"no_anchor_aux_late_trajectory_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def plot_aux_late_inset(
    df: pd.DataFrame,
    results_path: Path,
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
    min_step: int,
) -> None:
    summaries = {
        metric_short: append_aux_final_results(
            summarize_aux_trajectory(df, metric_key), results_path, metric_key
        )
        for metric_short, (metric_key, _metric_label) in METRICS.items()
    }
    summaries = {
        metric_short: summary[summary["plot_step"] >= min_step].copy()
        for metric_short, summary in summaries.items()
    }
    boundaries = [boundary for boundary in phase_boundaries(df) if boundary >= min_step]

    fig, axes = plt.subplots(1, len(METRICS), figsize=(7.35, 3.0), sharex=True)
    metric_items = list(METRICS.items())
    if len(metric_items) == 1:
        axes = [axes]

    for ax, (metric_short, (_metric_key, metric_label)) in zip(axes, metric_items):
        summary = summaries[metric_short]
        final_x = summary["plot_step"].max()

        focus = summary[summary["aux"] != "mis"].copy()
        ymin = (focus["mean"] - focus["ci95"]).min()
        ymax = (focus["mean"] + focus["ci95"]).max()
        pad = max(0.002, (ymax - ymin) * 0.18)
        ax.set_ylim(max(0.0, ymin - pad), min(1.0, ymax + pad))

        for aux in AUX_ORDER:
            data = summary[summary["aux"] == aux].sort_values("plot_step")
            if data.empty:
                continue
            style = AUX_TRAJECTORY_STYLES[aux]
            xs = data["plot_step"].to_numpy()
            ys = data["mean"].to_numpy()
            ci95 = data["ci95"].to_numpy()
            final_point = None
            if len(xs) and xs[-1] == final_x:
                final_point = (xs[-1], ys[-1])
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
                label=AUX_LABELS[aux],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=0.9,
                marker=style["marker"],
                markersize=1.9,
                markeredgewidth=0.5,
                markevery=max(1, len(xs_line) // 5),
            )
            ax.fill_between(
                xs_line,
                ys_line - ci95_line,
                ys_line + ci95_line,
                color=style["color"],
                alpha=0.045,
                linewidth=0,
            )
            if final_point is not None and final_point[1] >= ax.get_ylim()[0]:
                ax.scatter(
                    [final_point[0]],
                    [final_point[1]],
                    color=style["color"],
                    marker="X",
                    s=34,
                    linewidths=0.6,
                    zorder=4,
                )

        for boundary in boundaries:
            ax.axvline(boundary, color="0.68", linestyle=":", linewidth=0.75)
        ax.axvline(final_x, color="0.58", linestyle=":", linewidth=0.8)
        y0, y1 = ax.get_ylim()
        ax.text(
            final_x,
            y1,
            " final",
            rotation=90,
            va="top",
            ha="left",
            fontsize=6.6,
            color="0.36",
        )
        ax.set_ylabel(metric_label, fontsize=8)
        ax.set_xlabel("Optimizer steps", fontsize=8)
        ax.grid(True, axis="y", color="0.88", linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="both", labelsize=7.3)

        inset = ax.inset_axes([0.56, 0.10, 0.34, 0.38])
        mis = summary[summary["aux"] == "mis"].sort_values("plot_step")
        style = AUX_TRAJECTORY_STYLES["mis"]
        xs = mis["plot_step"].to_numpy()
        ys = mis["mean"].to_numpy()
        ci95 = mis["ci95"].to_numpy()
        final_point = None
        if len(xs) and xs[-1] == final_x:
            final_point = (xs[-1], ys[-1])
            xs_line = xs[:-1]
            ys_line = ys[:-1]
            ci95_line = ci95[:-1]
        else:
            xs_line = xs
            ys_line = ys
            ci95_line = ci95
        inset.plot(
            xs_line,
            ys_line,
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=0.8,
            marker=style["marker"],
            markersize=1.7,
            markeredgewidth=0.45,
        )
        inset.fill_between(
            xs_line,
            ys_line - ci95_line,
            ys_line + ci95_line,
            color=style["color"],
            alpha=0.045,
            linewidth=0,
        )
        if final_point is not None:
            inset.scatter(
                [final_point[0]],
                [final_point[1]],
                color=style["color"],
                marker="X",
                s=24,
                linewidths=0.5,
                zorder=4,
            )
        if not mis.empty:
            lo = (mis["mean"] - mis["ci95"]).min()
            hi = (mis["mean"] + mis["ci95"]).max()
            inset.set_ylim(max(0.0, lo - 0.04), min(1.0, hi + 0.04))
        inset.set_title("Mis", fontsize=6.8, pad=1)
        inset.tick_params(axis="both", labelsize=5.9, length=2)
        inset.grid(True, axis="y", color="0.90", linewidth=0.4)
        inset.spines["top"].set_visible(False)
        inset.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=1.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric_short, summary in summaries.items():
        summary.to_csv(output_dir / f"no_anchor_aux_{metric_short}_late_inset_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"no_anchor_aux_late_inset_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def plot_combined(
    df: pd.DataFrame,
    results_path: Path,
    output_dir: Path,
    formats: list[str],
    *,
    dpi: int,
) -> None:
    summaries = {
        metric_short: append_final_results(summarize(df, metric_key), results_path, metric_key)
        for metric_short, (metric_key, _metric_label) in METRICS.items()
    }

    fig, axes = plt.subplots(
        len(AUX_ORDER),
        len(METRICS),
        figsize=(7.35, 7.35),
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
            final_x = summary["plot_step"].max()

            for method in METHOD_ORDER:
                data = panel[panel["method"] == method].sort_values("plot_step")
                if data.empty:
                    continue
                style = METHOD_STYLES[method]
                xs = data["plot_step"].to_numpy()
                ys = data["mean"].to_numpy()
                ci95 = data["ci95"].to_numpy()
                final_point = None
                if len(xs) and xs[-1] == final_x:
                    final_point = (xs[-1], ys[-1])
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
                    markersize=1.9,
                    markeredgewidth=0.5,
                    markevery=max(1, len(xs_line) // 6),
                )
                ax.fill_between(
                    xs_line,
                    ys_line - ci95_line,
                    ys_line + ci95_line,
                    color=style["color"],
                    alpha=0.05,
                    linewidth=0,
                )
                if final_point is not None:
                    ax.scatter(
                        [final_point[0]],
                        [final_point[1]],
                        color=style["color"],
                        marker="X",
                        s=34,
                        linewidths=0.6,
                        zorder=4,
                    )

            ax.axvline(final_x, color="0.58", linestyle=":", linewidth=0.8)
            y0, y1 = ax.get_ylim()
            if row_idx == 0:
                ax.text(
                    final_x,
                    y1,
                    " final",
                    rotation=90,
                    va="top",
                    ha="left",
                    fontsize=6.6,
                    color="0.36",
                )
            ax.set_title(f"Aux = {AUX_LABELS[aux]}", fontsize=8.4, pad=4)
            ax.grid(True, axis="y", color="0.88", linewidth=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(axis="both", labelsize=7.1, labelleft=True)
            ax.set_ylabel(metric_label, fontsize=7.6)
            ax.set_xlabel("Optimizer steps after switch", fontsize=7.6)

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
        ncol=3,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1), h_pad=1.15, w_pad=1.3)

    output_dir.mkdir(parents=True, exist_ok=True)
    for metric_short, summary in summaries.items():
        summary.to_csv(output_dir / f"no_anchor_{metric_short}_postswitch_summary.csv", index=False)
    for fmt in formats:
        path = output_dir / f"no_anchor_postswitch_combined.{fmt}"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        print(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.trajectory)
    formats = [fmt.strip() for fmt in args.formats.split(",") if fmt.strip()]
    if args.plot in {"postswitch", "both"}:
        plot_combined(df, args.results, args.output_dir, formats, dpi=args.dpi)
    if args.plot in {"aux-trajectory", "both"}:
        plot_aux_trajectory(df, args.results, args.output_dir, formats, dpi=args.dpi)
    if args.plot in {"aux-late", "both"}:
        plot_aux_late_broken_axis(
            df,
            args.results,
            args.output_dir,
            formats,
            dpi=args.dpi,
            min_step=args.late_min_step,
        )
    if args.plot in {"aux-late-inset", "both"}:
        plot_aux_late_inset(
            df,
            args.results,
            args.output_dir,
            formats,
            dpi=args.dpi,
            min_step=args.late_min_step,
        )


if __name__ == "__main__":
    main()
