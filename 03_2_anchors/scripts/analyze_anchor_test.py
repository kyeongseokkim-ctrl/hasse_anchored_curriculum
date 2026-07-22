#!/usr/bin/env python3
"""Analyze Hasse-anchor controls.

This analysis reuses Hasse+Aux runs from the full-curriculum experiment and
combines them with Rnd, SmallGap, NonHasseRnd, and NonHasseSmallGap controls
trained in this folder.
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

HASSE_CONDITION_MAP = {
    "unc": "hasse_unc",
    "mis": "hasse_mis",
    "rnd": "hasse_rnd",
    "ext": "hasse_ext",
}
AUX_ORDER = ["unc", "mis", "rnd", "ext"]
CONTROL_METHODS = ["rnd", "smallgap", "nonhasse_rnd", "nonhasse_smallgap"]
TRAINED_CONDITIONS = [f"{method}_{aux}" for method in CONTROL_METHODS for aux in AUX_ORDER]
CONDITIONS = [
    condition
    for aux in AUX_ORDER
    for condition in (
        f"hasse_{aux}",
        f"rnd_{aux}",
        f"smallgap_{aux}",
        f"nonhasse_rnd_{aux}",
        f"nonhasse_smallgap_{aux}",
    )
]
COMPARISONS = [
    (f"hasse_{aux}_minus_{method}_{aux}", f"hasse_{aux}", f"{method}_{aux}")
    for aux in AUX_ORDER
    for method in CONTROL_METHODS
]
COMPARISONS.extend(
    [
        (f"smallgap_{aux}_minus_rnd_{aux}", f"smallgap_{aux}", f"rnd_{aux}")
        for aux in AUX_ORDER
    ]
)
COMPARISONS.extend(
    [
        (
            f"nonhasse_smallgap_{aux}_minus_nonhasse_rnd_{aux}",
            f"nonhasse_smallgap_{aux}",
            f"nonhasse_rnd_{aux}",
        )
        for aux in AUX_ORDER
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--hasse-runs-dir",
        type=Path,
        default=Path("../04_full_curriculum_with_hasse_aux/runs"),
        help="Runs directory from the full Hasse+Aux curriculum experiment.",
    )
    parser.add_argument(
        "--hasse-analysis-dir",
        type=Path,
        default=Path("../04_full_curriculum_with_hasse_aux/analysis_outputs"),
        help="Fallback full-curriculum analysis directory used when --hasse-runs-dir is unavailable.",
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


def anchor_summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*/*/anchor_test_summary.json"))


def hasse_summary_paths(runs_dir: Path) -> list[Path]:
    return sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*/*/aux_long_summary.json"))


def count_jsonl(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def normalized_final_rows(runs_dir: Path, hasse_runs_dir: Path, hasse_analysis_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hasse_paths = hasse_summary_paths(hasse_runs_dir)
    for path in hasse_paths:
        summary = read_json(path)
        source_condition = summary.get("condition")
        if source_condition not in HASSE_CONDITION_MAP:
            continue
        data_seed, train_seed = run_key(path)
        final = summary["metrics"][-1]
        row = {
            "condition": HASSE_CONDITION_MAP[source_condition],
            "source_condition": source_condition,
            "source_experiment": "04_full_curriculum_with_hasse_aux",
            "data_seed": data_seed,
            "train_seed": train_seed,
            "seed": summary["seed"],
            "data_dir": summary["data_dir"],
            "num_phase3_pairs": summary["phases"][-1]["num_pairs"],
        }
        row.update({key: final.get(key) for _, key in METRICS})
        rows.append(row)

    if not hasse_paths:
        for source_row in read_csv(hasse_analysis_dir / "curriculum_aux_results.csv"):
            source_condition = source_row.get("condition")
            if source_condition not in HASSE_CONDITION_MAP:
                continue
            row = {
                "condition": HASSE_CONDITION_MAP[source_condition],
                "source_condition": source_condition,
                "source_experiment": "04_full_curriculum_with_hasse_aux_analysis",
                "data_seed": source_row.get("data_seed"),
                "train_seed": source_row.get("train_seed"),
                "seed": source_row.get("seed"),
                "data_dir": source_row.get("data_dir"),
                "num_phase3_pairs": source_row.get("num_phase3_pairs"),
            }
            row.update({key: source_row.get(key) for _, key in METRICS})
            rows.append(row)

    for path in anchor_summary_paths(runs_dir):
        summary = read_json(path)
        condition = summary.get("condition")
        if condition not in TRAINED_CONDITIONS:
            continue
        data_seed, train_seed = run_key(path)
        final = summary["metrics"][-1]
        row = {
            "condition": condition,
            "source_condition": condition,
            "source_experiment": "03_2_anchors",
            "data_seed": data_seed,
            "train_seed": train_seed,
            "seed": summary["seed"],
            "data_dir": summary["data_dir"],
            "num_phase3_pairs": summary["phases"][-1]["num_pairs"],
        }
        row.update({key: final.get(key) for _, key in METRICS})
        rows.append(row)
    return rows


def normalized_trajectory_rows(runs_dir: Path, hasse_runs_dir: Path, hasse_analysis_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    hasse_paths = hasse_summary_paths(hasse_runs_dir)
    for path in hasse_paths:
        summary = read_json(path)
        source_condition = summary.get("condition")
        if source_condition not in HASSE_CONDITION_MAP:
            continue
        condition = HASSE_CONDITION_MAP[source_condition]
        data_seed, train_seed = run_key(path)
        for metric in summary["metrics"]:
            row = {
                "condition": condition,
                "source_condition": source_condition,
                "source_experiment": "04_full_curriculum_with_hasse_aux",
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

    if not hasse_paths:
        for source_row in read_csv(hasse_analysis_dir / "curriculum_aux_step_trajectory.csv"):
            source_condition = source_row.get("condition")
            if source_condition not in HASSE_CONDITION_MAP:
                continue
            row = {
                "condition": HASSE_CONDITION_MAP[source_condition],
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
            rows.append(row)

    for path in anchor_summary_paths(runs_dir):
        summary = read_json(path)
        condition = summary.get("condition")
        if condition not in TRAINED_CONDITIONS:
            continue
        data_seed, train_seed = run_key(path)
        for metric in summary["metrics"]:
            row = {
                "condition": condition,
                "source_condition": condition,
                "source_experiment": "03_2_anchors",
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


def budget_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for train_dir in sorted(runs_dir.glob("curriculum_aux_base/seed_*/train_seed_*")):
        data_seed = train_dir.parent.name
        train_seed = train_dir.name
        aux_dir = train_dir / "anchor_pairs"
        metadata = {}
        metadata_path = aux_dir / "metadata_anchor_test.json"
        if metadata_path.exists():
            metadata = read_json(metadata_path)
        num_hasse = count_jsonl(aux_dir / "pairs_hasse_train.jsonl")
        num_nonhasse_rnd = count_jsonl(aux_dir / "pairs_nonhasse_rnd_backbone_train.jsonl")
        num_nonhasse_smallgap = count_jsonl(aux_dir / "pairs_nonhasse_smallgap_backbone_train.jsonl")
        num_rnd = count_jsonl(aux_dir / "pairs_rnd_backbone_train.jsonl")
        num_smallgap = count_jsonl(aux_dir / "pairs_smallgap_backbone_train.jsonl")
        rows.append(
            {
                "data_seed": data_seed,
                "train_seed": train_seed,
                "num_hasse_pairs": num_hasse,
                "num_nonhasse_rnd_backbone_pairs": num_nonhasse_rnd,
                "num_nonhasse_smallgap_backbone_pairs": num_nonhasse_smallgap,
                "num_rnd_backbone_pairs": num_rnd,
                "num_smallgap_backbone_pairs": num_smallgap,
                "num_aux_unc": count_jsonl(aux_dir / "pairs_aux_unc.jsonl"),
                "num_aux_mis": count_jsonl(aux_dir / "pairs_aux_mis.jsonl"),
                "num_aux_rnd": count_jsonl(aux_dir / "pairs_aux_rnd.jsonl"),
                "num_aux_ext": count_jsonl(aux_dir / "pairs_aux_ext.jsonl"),
                "nonhasse_rnd_backbone_count_match": num_nonhasse_rnd == num_hasse,
                "nonhasse_smallgap_backbone_count_match": num_nonhasse_smallgap == num_hasse,
                "rnd_backbone_count_match": num_rnd == num_hasse,
                "smallgap_backbone_count_match": num_smallgap == num_hasse,
                "hasse_ext_count_match": metadata.get("hasse_ext_count_match"),
                "warm_nonhasse_rnd_backbone_overlap": metadata.get("warm_nonhasse_rnd_backbone_overlap"),
                "warm_nonhasse_smallgap_backbone_overlap": metadata.get("warm_nonhasse_smallgap_backbone_overlap"),
                "warm_rnd_backbone_overlap": metadata.get("warm_rnd_backbone_overlap"),
                "warm_smallgap_backbone_overlap": metadata.get("warm_smallgap_backbone_overlap"),
                "hasse_nonhasse_rnd_backbone_overlap": metadata.get("hasse_nonhasse_rnd_backbone_overlap"),
                "hasse_nonhasse_smallgap_backbone_overlap": metadata.get("hasse_nonhasse_smallgap_backbone_overlap"),
                "hasse_rnd_backbone_overlap": metadata.get("hasse_rnd_backbone_overlap"),
                "hasse_smallgap_backbone_overlap": metadata.get("hasse_smallgap_backbone_overlap"),
                "aux_nonhasse_rnd_backbone_overlap": metadata.get("aux_nonhasse_rnd_backbone_overlap"),
                "aux_nonhasse_smallgap_backbone_overlap": metadata.get("aux_nonhasse_smallgap_backbone_overlap"),
                "aux_rnd_backbone_overlap": metadata.get("aux_rnd_backbone_overlap"),
                "aux_smallgap_backbone_overlap": metadata.get("aux_smallgap_backbone_overlap"),
                "num_phase3_nonhasse_rnd_backbone_fallback_movies": metadata.get(
                    "num_phase3_nonhasse_rnd_backbone_fallback_movies"
                ),
                "num_phase3_nonhasse_smallgap_backbone_fallback_movies": metadata.get(
                    "num_phase3_nonhasse_smallgap_backbone_fallback_movies"
                ),
                "num_phase3_smallgap_backbone_fallback_movies": metadata.get(
                    "num_phase3_smallgap_backbone_fallback_movies"
                ),
                "num_phase3_rnd_backbone_fallback_movies": metadata.get(
                    "num_phase3_rnd_backbone_fallback_movies"
                ),
                "phase3_nonhasse_smallgap_min_gap": metadata.get("phase3_nonhasse_smallgap_min_gap"),
                "phase3_nonhasse_smallgap_max_gap": metadata.get("phase3_nonhasse_smallgap_max_gap"),
                "phase3_smallgap_min_gap": metadata.get("phase3_smallgap_min_gap"),
                "phase3_smallgap_max_gap": metadata.get("phase3_smallgap_max_gap"),
            }
        )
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

    lines = ["# Anchor Backbone Ablation Summary", ""]
    lines.append(
        "Hasse+Aux rows are reused from the full-curriculum experiment; "
        "Rnd+Aux, SmallGap+Aux, NonHasseRnd+Aux, and NonHasseSmallGap+Aux anchor rows are trained here."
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
    rows = normalized_final_rows(args.runs_dir, args.hasse_runs_dir, args.hasse_analysis_dir)
    trajectory = normalized_trajectory_rows(args.runs_dir, args.hasse_runs_dir, args.hasse_analysis_dir)
    budgets = budget_rows(args.runs_dir)
    tests = paired_tests(rows)

    final_fields = [
        "condition",
        "source_condition",
        "source_experiment",
        "data_seed",
        "train_seed",
        "seed",
        "data_dir",
        "num_phase3_pairs",
        *[key for _, key in METRICS],
    ]
    trajectory_fields = [
        "condition",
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
    budget_fields = [
        "data_seed",
        "train_seed",
        "num_hasse_pairs",
        "num_nonhasse_rnd_backbone_pairs",
        "num_nonhasse_smallgap_backbone_pairs",
        "num_rnd_backbone_pairs",
        "num_smallgap_backbone_pairs",
        "num_aux_unc",
        "num_aux_mis",
        "num_aux_rnd",
        "num_aux_ext",
        "nonhasse_rnd_backbone_count_match",
        "nonhasse_smallgap_backbone_count_match",
        "rnd_backbone_count_match",
        "smallgap_backbone_count_match",
        "hasse_ext_count_match",
        "warm_nonhasse_rnd_backbone_overlap",
        "warm_nonhasse_smallgap_backbone_overlap",
        "warm_rnd_backbone_overlap",
        "warm_smallgap_backbone_overlap",
        "hasse_nonhasse_rnd_backbone_overlap",
        "hasse_nonhasse_smallgap_backbone_overlap",
        "hasse_rnd_backbone_overlap",
        "hasse_smallgap_backbone_overlap",
        "aux_nonhasse_rnd_backbone_overlap",
        "aux_nonhasse_smallgap_backbone_overlap",
        "aux_rnd_backbone_overlap",
        "aux_smallgap_backbone_overlap",
        "num_phase3_nonhasse_rnd_backbone_fallback_movies",
        "num_phase3_nonhasse_smallgap_backbone_fallback_movies",
        "num_phase3_rnd_backbone_fallback_movies",
        "num_phase3_smallgap_backbone_fallback_movies",
        "phase3_nonhasse_smallgap_min_gap",
        "phase3_nonhasse_smallgap_max_gap",
        "phase3_smallgap_min_gap",
        "phase3_smallgap_max_gap",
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
    write_csv(args.output_dir / "anchor_test_results.csv", rows, final_fields)
    write_csv(args.output_dir / "anchor_test_step_trajectory.csv", trajectory, trajectory_fields)
    phase_rows = [row for row in trajectory if row.get("event") in {"initial", "phase_start_before_training", "phase_end"}]
    write_csv(args.output_dir / "anchor_test_phase_trajectory.csv", phase_rows, trajectory_fields)
    write_csv(args.output_dir / "anchor_test_budget_diagnostics.csv", budgets, budget_fields)
    write_csv(args.output_dir / "anchor_test_paired_tests.csv", tests, test_fields)
    write_markdown(args.output_dir / "anchor_test_summary.md", rows, tests)
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
