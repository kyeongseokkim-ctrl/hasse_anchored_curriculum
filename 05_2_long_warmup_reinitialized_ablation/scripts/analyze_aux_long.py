#!/usr/bin/env python3
"""Analyze long auxiliary experiment runs."""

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
    parser.add_argument("--aux-pairs-dir", type=Path, default=Path("aux_pairs"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_outputs"))
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_key(path: Path) -> tuple[str, str]:
    parts = path.parts
    return parts[-3], parts[-2]


def collect_rows(runs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(runs_dir.glob("*/aux_long_base/seed_*/train_seed_*/aux_long_summary.json")):
        summary = read_json(summary_path)
        data_seed, train_seed = run_key(summary_path)
        final = summary["phase3"]["metrics"][-1]
        row = {
            "condition": summary["condition"],
            "data_seed": data_seed,
            "train_seed": train_seed,
            "seed": summary["seed"],
            "aux_dir": summary["aux_dir"],
        }
        row.update({key: final.get(key) for _, key in METRICS})
        rows.append(row)
    return rows


def collect_budget_rows(aux_pairs_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metadata_path in sorted(aux_pairs_dir.glob("aux_long_base/seed_*/train_seed_*/metadata_aux.json")):
        data_seed = metadata_path.parts[-3]
        train_seed = metadata_path.parts[-2]
        metadata = read_json(metadata_path)
        rows.append(
            {
                "data_seed": data_seed,
                "train_seed": train_seed,
                "num_hasse_pairs": metadata.get("num_hasse_pairs"),
                "num_candidates_non_hasse": metadata.get("num_candidates_non_hasse"),
                "num_mis_available": metadata.get("num_mis_available"),
                "num_unc_available": metadata.get("num_unc_available"),
                "matched_n_total": metadata.get("matched_n_total"),
                "num_aux_mis": metadata.get("num_aux_mis"),
                "num_aux_unc": metadata.get("num_aux_unc"),
                "num_aux_rnd": metadata.get("num_aux_rnd"),
                "num_aux_ext": metadata.get("num_aux_ext"),
                "num_hasse_mis_pairs": metadata.get("num_hasse_mis_pairs"),
                "num_hasse_unc_pairs": metadata.get("num_hasse_unc_pairs"),
                "num_hasse_rnd_pairs": metadata.get("num_hasse_rnd_pairs"),
                "num_hasse_ext_pairs": metadata.get("num_hasse_ext_pairs"),
                "num_random_hasse_aux_budget_pairs": metadata.get("num_random_hasse_aux_budget_pairs"),
                "random_hasse_aux_budget_count_match": metadata.get("random_hasse_aux_budget_count_match"),
                "hasse_ext_count_match": metadata.get("hasse_ext_count_match"),
                "phase1_random_random_hasse_aux_budget_overlap": metadata.get(
                    "phase1_random_random_hasse_aux_budget_overlap"
                ),
                "phase2_random_random_hasse_aux_budget_overlap": metadata.get(
                    "phase2_random_random_hasse_aux_budget_overlap"
                ),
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
        by_key.setdefault((row["data_seed"], row["train_seed"]), {})[row["condition"]] = row
    comparisons = [
        ("unc", "mis"),
        ("unc", "rnd"),
        ("unc", "rnd_rnd"),
        ("rnd", "rnd_rnd"),
        ("ext", "rnd_rnd"),
        ("ext", "rnd"),
        ("ext", "unc"),
        ("ext", "mis"),
        ("mis", "rnd_rnd"),
    ]
    out: list[dict[str, Any]] = []
    for left, right in comparisons:
        paired = [
            (value[left], value[right])
            for value in by_key.values()
            if left in value and right in value
        ]
        for metric_name, metric_key in METRICS:
            diffs = [float(a[metric_key]) - float(b[metric_key]) for a, b in paired]
            if not diffs:
                continue
            sd = stdev(diffs) if len(diffs) > 1 else 0.0
            se = sd / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
            if stats is not None and len(diffs) > 1:
                p_value = float(stats.ttest_1samp(diffs, 0.0).pvalue)
                ci_half = float(stats.t.ppf(0.975, len(diffs) - 1)) * se
            else:
                p_value = float("nan")
                ci_half = float("nan")
            out.append(
                {
                    "comparison": f"{left}_minus_{right}",
                    "metric": metric_name,
                    "metric_key": metric_key,
                    "n": len(diffs),
                    "mean_diff": mean(diffs),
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
    lines = ["# Long Auxiliary Experiment Summary", "", "## Final Averages", ""]
    header = ["Condition", *[name for name, _ in METRICS]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for condition in ["unc", "mis", "rnd", "ext", "rnd_rnd"]:
        values = []
        for _, key in METRICS:
            metric_values = [float(row[key]) for row in by_condition.get(condition, []) if row.get(key) is not None]
            values.append(f"{mean(metric_values):.6f}" if metric_values else "NA")
        lines.append("| " + " | ".join([condition, *values]) + " |")
    lines.extend(["", "## Paired Differences", ""])
    lines.append("| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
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
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_rows(args.runs_dir)
    result_fields = ["condition", "data_seed", "train_seed", "seed", "aux_dir", *[key for _, key in METRICS]]
    write_csv(args.output_dir / "aux_long_results.csv", rows, result_fields)
    budget_rows = collect_budget_rows(args.aux_pairs_dir)
    budget_fields = [
        "data_seed",
        "train_seed",
        "num_hasse_pairs",
        "num_candidates_non_hasse",
        "num_mis_available",
        "num_unc_available",
        "matched_n_total",
        "num_aux_mis",
        "num_aux_unc",
        "num_aux_rnd",
        "num_aux_ext",
        "num_hasse_mis_pairs",
        "num_hasse_unc_pairs",
        "num_hasse_rnd_pairs",
        "num_hasse_ext_pairs",
        "num_random_hasse_aux_budget_pairs",
        "random_hasse_aux_budget_count_match",
        "hasse_ext_count_match",
        "phase1_random_random_hasse_aux_budget_overlap",
        "phase2_random_random_hasse_aux_budget_overlap",
    ]
    write_csv(args.output_dir / "aux_long_budget_diagnostics.csv", budget_rows, budget_fields)
    tests = paired_tests(rows)
    test_fields = ["comparison", "metric", "metric_key", "n", "mean_diff", "ci95_half", "wins", "losses", "ties", "p_value"]
    write_csv(args.output_dir / "aux_long_paired_tests.csv", tests, test_fields)
    write_markdown(args.output_dir / "aux_long_summary.md", rows, tests)
    print(f"Wrote {args.output_dir}")


if __name__ == "__main__":
    main()
