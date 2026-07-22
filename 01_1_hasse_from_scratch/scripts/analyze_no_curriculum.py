#!/usr/bin/env python3
"""Analyze no-curriculum diagnostic runs."""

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


def run_key(path: Path) -> tuple[str, str, str]:
    parts = path.parts
    try:
        condition = parts[-5]
        data_seed = parts[-3]
        train_seed = parts[-2]
    except IndexError:
        condition = "unknown_condition"
        data_seed = "unknown_data_seed"
        train_seed = "unknown_train_seed"
    return condition, data_seed, train_seed


def collect_metric_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("*/*/seed_*/train_seed_*/metrics.json"))


def final_metric_row(metrics_path: Path) -> dict[str, Any]:
    condition, data_seed, train_seed = run_key(metrics_path)
    metrics = read_json(metrics_path)
    args = read_json(metrics_path.parent / "args.json")
    final = metrics[-1]
    return {
        "condition": condition,
        "data_seed": data_seed,
        "train_seed": train_seed,
        "seed": args.get("seed"),
        "data_dir": args.get("data_dir"),
        "train_pairs": args.get("train_pairs"),
        "epochs": args.get("epochs"),
        "global_step": final.get("global_step"),
        **{key: final.get(key) for _, key in METRICS},
    }


def trajectory_rows(metrics_path: Path) -> list[dict[str, Any]]:
    condition, data_seed, train_seed = run_key(metrics_path)
    args = read_json(metrics_path.parent / "args.json")
    rows = []
    for row in read_json(metrics_path):
        rows.append(
            {
                "condition": condition,
                "data_seed": data_seed,
                "train_seed": train_seed,
                "seed": args.get("seed"),
                "train_pairs": args.get("train_pairs"),
                "epoch": row.get("epoch"),
                "global_step": row.get("global_step"),
                "event": "initial" if row.get("epoch") == 0 else "step" if row.get("intermediate") else "epoch_end",
                "intermediate": row.get("intermediate"),
                "train_loss": row.get("train_loss"),
                **{key: row.get(key) for _, key in METRICS},
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def average_and_se(values: list[float]) -> tuple[float, float]:
    avg = mean(values)
    se = stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return avg, se


def paired_tests(rows: list[dict[str, Any]], treatment: str, baseline: str) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["data_seed"], row["train_seed"])
        by_key.setdefault(key, {})[row["condition"]] = row

    paired = [
        (key, value[treatment], value[baseline])
        for key, value in sorted(by_key.items())
        if treatment in value and baseline in value
    ]

    out = []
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
                "comparison": f"{treatment}_minus_{baseline}",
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


def write_markdown(path: Path, rows: list[dict[str, Any]], tests: list[dict[str, Any]]) -> None:
    by_condition: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_condition.setdefault(row["condition"], []).append(row)

    lines = ["# No-Curriculum Diagnostic Summary", ""]
    lines.append("## Final Averages")
    lines.append("")
    header = ["Condition", *[name for name, _ in METRICS]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for condition in sorted(by_condition):
        values = []
        for _, key in METRICS:
            metric_values = [float(row[key]) for row in by_condition[condition] if row.get(key) is not None]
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

    metric_paths = collect_metric_paths(args.runs_dir)
    final_rows = [final_metric_row(path) for path in metric_paths]
    trajectory = []
    for path in metric_paths:
        trajectory.extend(trajectory_rows(path))

    final_fields = [
        "condition",
        "data_seed",
        "train_seed",
        "seed",
        "data_dir",
        "train_pairs",
        "epochs",
        "global_step",
        *[key for _, key in METRICS],
    ]
    trajectory_fields = [
        "condition",
        "data_seed",
        "train_seed",
        "seed",
        "train_pairs",
        "epoch",
        "global_step",
        "event",
        "intermediate",
        "train_loss",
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

    tests = paired_tests(final_rows, "hasse", "rnd")
    write_csv(args.output_dir / "no_curriculum_results.csv", final_rows, final_fields)
    write_csv(args.output_dir / "no_curriculum_step_trajectory.csv", trajectory, trajectory_fields)
    write_csv(args.output_dir / "no_curriculum_paired_tests.csv", tests, test_fields)
    write_markdown(args.output_dir / "no_curriculum_summary.md", final_rows, tests)
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
