#!/usr/bin/env python3
"""Analyze continuous curriculum experiment runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any

try:
    from scipy import stats
except Exception:  # pragma: no cover
    stats = None


CONDITIONS = ["ext_rnd_hasse", "rnd_rnd_hasse", "ext_rnd_rnd", "rnd_rnd_rnd"]
COMPARISONS = [
    ("ext_effect_with_hasse", "ext_rnd_hasse", "rnd_rnd_hasse"),
    ("late_hasse_after_ext", "ext_rnd_hasse", "ext_rnd_rnd"),
    ("late_hasse_after_rnd", "rnd_rnd_hasse", "rnd_rnd_rnd"),
    ("full_curriculum_vs_random", "ext_rnd_hasse", "rnd_rnd_rnd"),
]
METRICS = [
    ("Full", "pair_acc_full"),
    ("Gap1", "pair_acc_gap_1"),
    ("Spearman", "spearman_mean"),
    ("Kendall", "kendall_mean"),
    ("NDCG@10", "ndcg_at_10"),
    ("NDCG@20", "ndcg_at_20"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("*/*/seed_*/train_seed_*/curriculum_summary.json"))


def run_key(path: Path) -> tuple[str, str]:
    parts = path.parts
    try:
        train_seed = parts[-2]
        data_seed = parts[-3]
    except IndexError:
        data_seed = "unknown_data_seed"
        train_seed = "unknown_train_seed"
    return data_seed, train_seed


def final_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in summary_paths(runs_dir):
        summary = read_json(path)
        data_seed, train_seed = run_key(path)
        final = summary["metrics"][-1]
        row = {
            "condition": summary["condition"],
            "data_seed": data_seed,
            "train_seed": train_seed,
            "seed": summary["seed"],
            "data_dir": summary["data_dir"],
        }
        row.update({key: final.get(key) for _, key in METRICS})
        rows.append(row)
    return rows


def trajectory_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in summary_paths(runs_dir):
        summary = read_json(path)
        data_seed, train_seed = run_key(path)
        for metric in summary["metrics"]:
            row = {
                "condition": summary["condition"],
                "data_seed": data_seed,
                "train_seed": train_seed,
                "seed": summary["seed"],
                "global_step": metric.get("global_step"),
                "phase_index": metric.get("phase_index"),
                "phase": metric.get("phase"),
                "phase_local_step": metric.get("phase_local_step"),
                "event": metric.get("event"),
                "intermediate": metric.get("intermediate"),
                "train_pairs": metric.get("train_pairs"),
                "num_train_pairs": metric.get("num_train_pairs"),
                "train_loss": metric.get("train_loss"),
                "learning_rate": metric.get("learning_rate"),
            }
            row.update({key: metric.get(key) for _, key in METRICS})
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def paired_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["data_seed"], row["train_seed"])
        by_key.setdefault(key, {})[row["condition"]] = row

    out = []
    for comparison, treatment, baseline in COMPARISONS:
        paired = [
            (key, values[treatment], values[baseline])
            for key, values in sorted(by_key.items())
            if treatment in values and baseline in values
        ]
        for metric_name, metric_key in METRICS:
            diffs = [
                float(treat[metric_key]) - float(base[metric_key])
                for _, treat, base in paired
                if treat.get(metric_key) is not None and base.get(metric_key) is not None
            ]
            if not diffs:
                continue
            avg = mean(diffs)
            sd = stdev(diffs) if len(diffs) > 1 else 0.0
            se = sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
            if stats is not None and len(diffs) > 1:
                t_result = stats.ttest_1samp(diffs, 0.0)
                p_value = float(t_result.pvalue)
                tcrit = float(stats.t.ppf(0.975, len(diffs) - 1))
                ci_half = tcrit * se
            else:
                p_value = float("nan")
                ci_half = float("nan")
            out.append(
                {
                    "comparison": comparison,
                    "metric": metric_name,
                    "metric_key": metric_key,
                    "n": len(diffs),
                    "mean_diff": avg,
                    "ci95_half": ci_half,
                    "wins": sum(1 for diff in diffs if diff > 0),
                    "losses": sum(1 for diff in diffs if diff < 0),
                    "ties": sum(1 for diff in diffs if diff == 0),
                    "p_value": p_value,
                }
            )
    return out


def average_and_se(values: list[float]) -> tuple[float, float]:
    avg = mean(values)
    se = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return avg, se


def write_markdown(path: Path, rows: list[dict[str, Any]], tests: list[dict[str, Any]]) -> None:
    by_condition: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], []).append(row)

    lines = ["# Continuous Curriculum Experiment Summary", ""]
    lines.append("## Final Averages")
    lines.append("")
    header = ["Condition", *[name for name, _ in METRICS]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for condition in CONDITIONS:
        condition_rows = by_condition.get(condition, [])
        if not condition_rows:
            continue
        values = []
        for _, key in METRICS:
            metric_values = [float(row[key]) for row in condition_rows if row.get(key) is not None]
            if metric_values:
                avg, se = average_and_se(metric_values)
                values.append(f"{avg:.6f} +/- {se:.6f}")
            else:
                values.append("NA")
        lines.append("| " + " | ".join([condition, *values]) + " |")

    lines.extend(["", "## Paired Differences", ""])
    if tests:
        header = ["Comparison", "Metric", "Mean diff.", "95% CI half", "Wins", "p-value"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in tests:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["comparison"],
                        row["metric"],
                        f"{row['mean_diff']:.6f}",
                        f"{row['ci95_half']:.6f}" if not math.isnan(row["ci95_half"]) else "NA",
                        f"{row['wins']}/{row['n']}",
                        f"{row['p_value']:.6f}" if not math.isnan(row["p_value"]) else "NA",
                    ]
                )
                + " |"
            )
    else:
        lines.append("No paired comparisons found.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = final_rows(args.runs_dir)
    trajectory = trajectory_rows(args.runs_dir)
    tests = paired_tests(rows)

    result_fields = ["condition", "data_seed", "train_seed", "seed", "data_dir", *[key for _, key in METRICS]]
    trajectory_fields = [
        "condition",
        "data_seed",
        "train_seed",
        "seed",
        "global_step",
        "phase_index",
        "phase",
        "phase_local_step",
        "event",
        "intermediate",
        "train_pairs",
        "num_train_pairs",
        "train_loss",
        "learning_rate",
        *[key for _, key in METRICS],
    ]
    test_fields = [
        "comparison",
        "metric",
        "metric_key",
        "n",
        "mean_diff",
        "ci95_half",
        "wins",
        "losses",
        "ties",
        "p_value",
    ]

    write_csv(args.output_dir / "curriculum_results.csv", rows, result_fields)
    write_csv(args.output_dir / "curriculum_step_trajectory.csv", trajectory, trajectory_fields)
    phase_rows = [row for row in trajectory if row.get("event") in {"initial", "phase_start_before_training", "phase_end"}]
    write_csv(args.output_dir / "curriculum_phase_trajectory.csv", phase_rows, trajectory_fields)
    write_csv(args.output_dir / "curriculum_paired_tests.csv", tests, test_fields)
    write_markdown(args.output_dir / "curriculum_summary.md", rows, tests)
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
