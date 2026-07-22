#!/usr/bin/env python3
"""Analyze Aux-only final-stage runs against anchored counterparts.

Experiment 3.1 trains Aux-only final stages after the same Ext->Rnd warm-up.
This analyzer combines those rows with reused Hasse+Aux rows from Experiment 4
and Rnd+Aux rows from Experiment 3.2, so the final-stage backbone can be compared
under the same auxiliary selector.
"""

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

AUX_ORDER = ("unc", "mis", "rnd", "ext")
BACKBONE_ORDER = ("hasse", "rnd", "aux")
CONDITIONS = [f"{backbone}_{aux}" for aux in AUX_ORDER for backbone in BACKBONE_ORDER]
HASSE_CONDITION_MAP = {aux: f"hasse_{aux}" for aux in AUX_ORDER}
AUX_CONDITION_MAP = {f"aux_{aux}": f"aux_{aux}" for aux in AUX_ORDER}
RND_CONDITIONS = [f"rnd_{aux}" for aux in AUX_ORDER]

COMPARISONS = []
for aux in AUX_ORDER:
    COMPARISONS.extend(
        [
            (f"hasse_{aux}_minus_aux_{aux}", f"hasse_{aux}", f"aux_{aux}"),
            (f"rnd_{aux}_minus_aux_{aux}", f"rnd_{aux}", f"aux_{aux}"),
            (f"hasse_{aux}_minus_rnd_{aux}", f"hasse_{aux}", f"rnd_{aux}"),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--hasse-runs-dir",
        type=Path,
        default=Path("../04_full_curriculum_with_hasse_aux/runs"),
        help="Runs directory from Experiment 4 containing Hasse+Aux rows.",
    )
    parser.add_argument(
        "--hasse-analysis-dir",
        type=Path,
        default=Path("../04_full_curriculum_with_hasse_aux/analysis_outputs"),
        help="Fallback Experiment 4 analysis directory used when runs are not available.",
    )
    parser.add_argument(
        "--rnd-runs-dir",
        type=Path,
        default=Path("../03_2_anchors/runs"),
        help="Runs directory from Experiment 3.2 containing Rnd+Aux rows.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_key(path: Path) -> tuple[str, str]:
    parts = path.parts
    try:
        train_seed = parts[-3]
        data_seed = parts[-4]
    except IndexError:
        data_seed = "unknown_data_seed"
        train_seed = "unknown_train_seed"
    return data_seed, train_seed


def hasse_summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*/*/aux_long_summary.json"))


def rnd_summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*/*/anchor_test_summary.json"))


def aux_summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*/*/no_anchor_summary.json"))


def final_row(path: Path, condition: str, source_experiment: str) -> dict[str, Any]:
    summary = read_json(path)
    data_seed, train_seed = run_key(path)
    final = summary["metrics"][-1]
    metadata = (
        summary.get("no_anchor_metadata")
        or summary.get("anchor_metadata")
        or summary.get("aux_metadata")
        or {}
    )
    row = {
        "condition": condition,
        "aux": condition.split("_", 1)[1],
        "backbone": condition.split("_", 1)[0],
        "source_condition": summary.get("condition"),
        "source_experiment": source_experiment,
        "data_seed": data_seed,
        "train_seed": train_seed,
        "seed": summary.get("seed"),
        "data_dir": summary.get("data_dir"),
        "num_phase3_pairs": summary["phases"][-1]["num_pairs"],
        "num_hasse_pairs": metadata.get("num_hasse_pairs"),
        "num_aux_unc": metadata.get("num_aux_unc"),
        "num_aux_mis": metadata.get("num_aux_mis"),
        "num_aux_rnd": metadata.get("num_aux_rnd"),
        "num_aux_ext": metadata.get("num_aux_ext"),
    }
    row.update({key: final.get(key) for _, key in METRICS})
    return row


def trajectory_rows(path: Path, condition: str, source_experiment: str) -> list[dict[str, Any]]:
    summary = read_json(path)
    data_seed, train_seed = run_key(path)
    rows = []
    for metric in summary["metrics"]:
        row = {
            "condition": condition,
            "aux": condition.split("_", 1)[1],
            "backbone": condition.split("_", 1)[0],
            "source_condition": summary.get("condition"),
            "source_experiment": source_experiment,
            "data_seed": data_seed,
            "train_seed": train_seed,
            "seed": summary.get("seed"),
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


def collect_rows(
    runs_dir: Path,
    hasse_runs_dir: Path,
    hasse_analysis_dir: Path,
    rnd_runs_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    final_rows = []
    step_rows = []

    hasse_paths = hasse_summary_paths(hasse_runs_dir)
    for path in hasse_paths:
        summary = read_json(path)
        source_condition = summary.get("condition")
        if source_condition not in HASSE_CONDITION_MAP:
            continue
        condition = HASSE_CONDITION_MAP[source_condition]
        final_rows.append(final_row(path, condition, "04_full_curriculum_with_hasse_aux"))
        step_rows.extend(trajectory_rows(path, condition, "04_full_curriculum_with_hasse_aux"))

    if not hasse_paths:
        for source_row in read_csv(hasse_analysis_dir / "curriculum_aux_results.csv"):
            source_condition = source_row.get("condition")
            if source_condition not in HASSE_CONDITION_MAP:
                continue
            condition = HASSE_CONDITION_MAP[source_condition]
            row = {
                "condition": condition,
                "aux": condition.split("_", 1)[1],
                "backbone": condition.split("_", 1)[0],
                "source_condition": source_condition,
                "source_experiment": "04_full_curriculum_with_hasse_aux_analysis",
                "data_seed": source_row.get("data_seed"),
                "train_seed": source_row.get("train_seed"),
                "seed": source_row.get("seed"),
                "data_dir": source_row.get("data_dir"),
                "num_phase3_pairs": source_row.get("num_phase3_pairs"),
                "num_hasse_pairs": None,
                "num_aux_unc": None,
                "num_aux_mis": None,
                "num_aux_rnd": None,
                "num_aux_ext": None,
            }
            row.update({key: source_row.get(key) for _, key in METRICS})
            final_rows.append(row)

        for source_row in read_csv(hasse_analysis_dir / "curriculum_aux_step_trajectory.csv"):
            source_condition = source_row.get("condition")
            if source_condition not in HASSE_CONDITION_MAP:
                continue
            condition = HASSE_CONDITION_MAP[source_condition]
            row = {
                "condition": condition,
                "aux": condition.split("_", 1)[1],
                "backbone": condition.split("_", 1)[0],
                "source_condition": source_condition,
                "source_experiment": "04_full_curriculum_with_hasse_aux_analysis",
                "data_seed": source_row.get("data_seed"),
                "train_seed": source_row.get("train_seed"),
                "seed": source_row.get("seed"),
                "global_step": source_row.get("global_step"),
                "phase_index": source_row.get("phase_index"),
                "phase": source_row.get("phase"),
                "phase_local_step": source_row.get("phase_local_step"),
                "event": source_row.get("event"),
                "intermediate": source_row.get("intermediate"),
                "train_pairs": source_row.get("train_pairs"),
                "num_train_pairs": source_row.get("num_train_pairs"),
                "train_loss": source_row.get("train_loss"),
                "learning_rate": source_row.get("learning_rate"),
            }
            row.update({key: source_row.get(key) for _, key in METRICS})
            step_rows.append(row)

    for path in rnd_summary_paths(rnd_runs_dir):
        summary = read_json(path)
        condition = summary.get("condition")
        if condition not in RND_CONDITIONS:
            continue
        final_rows.append(final_row(path, condition, "03_2_anchors"))
        step_rows.extend(trajectory_rows(path, condition, "03_2_anchors"))

    for path in aux_summary_paths(runs_dir):
        summary = read_json(path)
        source_condition = summary.get("condition")
        if source_condition not in AUX_CONDITION_MAP:
            continue
        condition = AUX_CONDITION_MAP[source_condition]
        final_rows.append(final_row(path, condition, "03_1_aux_only_continuation"))
        step_rows.extend(trajectory_rows(path, condition, "03_1_aux_only_continuation"))

    return final_rows, step_rows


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
            values
            for values in by_key.values()
            if treatment in values and baseline in values
        ]
        for metric_name, metric_key in METRICS:
            diffs = [
                float(values[treatment][metric_key]) - float(values[baseline][metric_key])
                for values in paired
                if values[treatment].get(metric_key) is not None
                and values[baseline].get(metric_key) is not None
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
                    "se": se,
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

    lines = ["# No-Anchor Aux-Only Summary", ""]
    lines.append(
        "This analysis compares Hasse+Aux, Rnd+Aux, and Aux-only final stages after the same Ext->Rnd warm-up."
    )
    lines.extend(["", "## Final Averages", ""])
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
        header = ["Comparison", "Metric", "Mean diff.", "SE", "95% CI half", "Wins", "p-value"]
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
                        f"{row['se']:.6f}",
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
    rows, trajectory = collect_rows(args.runs_dir, args.hasse_runs_dir, args.hasse_analysis_dir, args.rnd_runs_dir)
    tests = paired_tests(rows)

    final_fields = [
        "condition",
        "aux",
        "backbone",
        "source_condition",
        "source_experiment",
        "data_seed",
        "train_seed",
        "seed",
        "data_dir",
        "num_phase3_pairs",
        "num_hasse_pairs",
        "num_aux_unc",
        "num_aux_mis",
        "num_aux_rnd",
        "num_aux_ext",
        *[key for _, key in METRICS],
    ]
    trajectory_fields = [
        "condition",
        "aux",
        "backbone",
        "source_condition",
        "source_experiment",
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
        "se",
        "ci95_half",
        "wins",
        "losses",
        "ties",
        "p_value",
    ]

    write_csv(args.output_dir / "no_anchor_results.csv", rows, final_fields)
    write_csv(args.output_dir / "no_anchor_step_trajectory.csv", trajectory, trajectory_fields)
    phase_rows = [row for row in trajectory if row.get("event") in {"initial", "phase_start_before_training", "phase_end"}]
    write_csv(args.output_dir / "no_anchor_phase_trajectory.csv", phase_rows, trajectory_fields)
    write_csv(args.output_dir / "no_anchor_paired_tests.csv", tests, test_fields)
    write_markdown(args.output_dir / "no_anchor_summary.md", rows, tests)
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
