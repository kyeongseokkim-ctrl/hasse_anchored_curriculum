"""Compare recorded full evaluations with the original MovieLens results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import ROOT


REFERENCE = ROOT / "tests" / "endpoints.csv"
METRICS = (
    "pair_acc_full", "pair_acc_gap_1", "spearman_mean",
    "kendall_mean", "ndcg_at_10", "ndcg_at_20",
)


def targets(args: argparse.Namespace) -> dict[Path, list[dict]]:
    runs: dict[Path, list[dict]] = {}
    with REFERENCE.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            expected = {
                "experiment": row["experiment"],
                "condition": row["condition"],
                "data_seed": int(row["data_seed"]),
                "train_seed": int(row["train_seed"]),
            }
            if any(getattr(args, key) not in (None, value) for key, value in expected.items()):
                continue
            path = Path(
                row["experiment"], row["condition"], "d" + row["data_seed"], "t" + row["train_seed"]
            )
            expected["global_step"] = int(row["global_step"])
            expected.update({key: float(row[key]) for key in METRICS})
            runs.setdefault(path, []).append(expected)
    return runs


def compare(history: list[dict], expected: dict) -> tuple[str, str]:
    early = expected["experiment"] == "scratch" and expected["global_step"] == 100
    event = "early_end" if early else "stage_end"
    rows = [row for row in history if row.get("event") == event]
    if not rows:
        return "missing", event
    if early and len(rows) != 1:
        return "different", "duplicate early_end"
    actual = rows[-1]
    differences = [key for key, value in expected.items() if actual.get(key) != value]
    if differences:
        key = differences[0]
        details = f"{key} expected {expected[key]!r}, got {actual.get(key)!r}"
        if len(differences) > 1:
            details += f" (+{len(differences) - 1} more)"
        return "different", details
    return "exact", ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT / "runs")
    parser.add_argument("--data-seed", type=int)
    parser.add_argument("--train-seed", type=int)
    parser.add_argument("--experiment")
    parser.add_argument("--condition")
    parser.add_argument(
        "--available", action="store_true", help="Skip runs without a metrics.json file"
    )
    args = parser.parse_args(argv)

    counts = {"exact": 0, "different": 0, "missing": 0, "skipped": 0}
    for run, endpoints in targets(args).items():
        try:
            history = json.loads((args.root / run / "metrics.json").read_text(encoding="utf-8"))
            if not isinstance(history, list) or not all(isinstance(row, dict) for row in history):
                raise ValueError("expected a list of evaluation records")
        except FileNotFoundError:
            counts["skipped" if args.available else "missing"] += len(endpoints)
            if not args.available and counts["missing"] <= 10:
                print(f"missing {run}/metrics.json")
            continue
        except (ValueError, OSError) as exc:
            counts["different"] += len(endpoints)
            if counts["different"] <= 10:
                print(f"invalid {run}/metrics.json ({exc})")
            continue
        for endpoint in endpoints:
            status, details = compare(history, endpoint)
            counts[status] += 1
            if details and counts[status] <= 10:
                print(f"{status} {run} step {endpoint['global_step']} {details}")
    print("Endpoints", *(f"{key}={value}" for key, value in counts.items()))
    if counts["missing"] > 10 or counts["different"] > 10:
        print("Showing up to 10 missing and 10 different endpoints.")
    if not sum(counts.values()):
        print("No reference rows matched the filters.")
    return 0 if counts["exact"] and not (counts["different"] or counts["missing"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
