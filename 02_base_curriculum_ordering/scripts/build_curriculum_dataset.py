#!/usr/bin/env python3
"""Build phase-specific pair files for the curriculum ablation."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-pairs", type=str, default="pairs_eval_full.jsonl")
    parser.add_argument("--hasse-pairs", type=str, default="pairs_hasse_train.jsonl")
    parser.add_argument("--eval-pairs", type=str, default="pairs_test_heldout_movies_full.jsonl")
    parser.add_argument("--no-overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pair_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["movie_id"], row["pos_tag_id"], row["neg_tag_id"]


def group_by_movie(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["movie_id"]].append(row)
    return dict(grouped)


def count_by_movie(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(row["movie_id"] for row in rows))


def gap_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["tier_gap"]) for row in rows).items(), key=lambda x: int(x[0])))


def sample_matched_by_movie(
    source_pairs: list[dict[str, Any]],
    target_counts: dict[str, int],
    rng: random.Random,
    label: str,
    excluded_keys: set[tuple[str, str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_by_movie = group_by_movie(source_pairs)
    excluded_keys = excluded_keys or set()
    sampled: list[dict[str, Any]] = []
    fallback_movies: list[str] = []
    for movie_id, count in sorted(target_counts.items()):
        pool = source_by_movie[movie_id]
        filtered_pool = [row for row in pool if pair_key(row) not in excluded_keys]
        if len(filtered_pool) >= count:
            pool = filtered_pool
        else:
            fallback_movies.append(movie_id)
        if len(pool) < count:
            raise ValueError(f"Movie {movie_id} has {len(pool)} source pairs, need {count}.")
        sampled.extend({**row, "random_matched_to": label} for row in rng.sample(pool, count))
    return sampled, {
        f"{label}_fallback_movies": fallback_movies,
        f"num_{label}_fallback_movies": len(fallback_movies),
    }


def select_extreme_pairs(source_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_movie = group_by_movie(source_pairs)
    extreme: list[dict[str, Any]] = []
    for movie_id, rows in sorted(by_movie.items()):
        max_gap = max(int(row["tier_gap"]) for row in rows)
        extreme.extend({**row, "curriculum_type": "ext"} for row in rows if int(row["tier_gap"]) == max_gap)
    return extreme


def main() -> None:
    args = parse_args()
    if args.no_overwrite and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = read_jsonl(args.base_data_dir / "items.jsonl")
    source_pairs = read_jsonl(args.base_data_dir / args.source_pairs)
    hasse_pairs = read_jsonl(args.base_data_dir / args.hasse_pairs)
    eval_pairs = read_jsonl(args.base_data_dir / args.eval_pairs)
    base_metadata = read_json(args.base_data_dir / "metadata.json")

    ext_pairs = select_extreme_pairs(source_pairs)
    ext_counts = count_by_movie(ext_pairs)
    hasse_counts = count_by_movie(hasse_pairs)
    ext_keys = {pair_key(row) for row in ext_pairs}
    random_phase1_ext_budget, phase1_stats = sample_matched_by_movie(
        source_pairs,
        ext_counts,
        random.Random(args.seed + 101),
        "phase1_ext_budget",
        excluded_keys=ext_keys,
    )
    phase1_random_keys = {pair_key(row) for row in random_phase1_ext_budget}
    early_keys = ext_keys | phase1_random_keys
    random_phase2_hasse_budget, phase2_stats = sample_matched_by_movie(
        source_pairs,
        hasse_counts,
        random.Random(args.seed + 202),
        "phase2_hasse_budget",
        excluded_keys=early_keys,
    )
    phase2_random_keys = {pair_key(row) for row in random_phase2_hasse_budget}
    random_phase3_hasse_budget, phase3_stats = sample_matched_by_movie(
        source_pairs,
        hasse_counts,
        random.Random(args.seed + 303),
        "phase3_hasse_budget",
        excluded_keys=early_keys | phase2_random_keys,
    )

    write_jsonl(args.output_dir / "items.jsonl", items)
    write_jsonl(args.output_dir / "pairs_eval_full.jsonl", source_pairs)
    write_jsonl(args.output_dir / "pairs_test_heldout_movies_full.jsonl", eval_pairs)
    write_jsonl(args.output_dir / "pairs_ext_phase1_train.jsonl", ext_pairs)
    write_jsonl(args.output_dir / "pairs_random_phase1_ext_budget_train.jsonl", random_phase1_ext_budget)
    write_jsonl(args.output_dir / "pairs_random_phase2_hasse_budget_train.jsonl", random_phase2_hasse_budget)
    write_jsonl(args.output_dir / "pairs_hasse_phase3_train.jsonl", hasse_pairs)
    write_jsonl(args.output_dir / "pairs_random_phase3_hasse_budget_train.jsonl", random_phase3_hasse_budget)

    metadata = {
        "base_data_dir": str(args.base_data_dir),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "num_items": len(items),
        "num_source_pairs": len(source_pairs),
        "num_eval_pairs": len(eval_pairs),
        "num_ext_pairs": len(ext_pairs),
        "num_random_phase1_ext_budget_pairs": len(random_phase1_ext_budget),
        "num_hasse_pairs": len(hasse_pairs),
        "num_random_phase2_hasse_budget_pairs": len(random_phase2_hasse_budget),
        "num_random_phase3_hasse_budget_pairs": len(random_phase3_hasse_budget),
        "phase1_random_ext_count_match": count_by_movie(random_phase1_ext_budget) == ext_counts,
        "phase2_random_hasse_count_match": count_by_movie(random_phase2_hasse_budget) == hasse_counts,
        "phase3_random_hasse_count_match": count_by_movie(random_phase3_hasse_budget) == hasse_counts,
        "ext_gap_counts": gap_counts(ext_pairs),
        "random_phase1_ext_budget_gap_counts": gap_counts(random_phase1_ext_budget),
        "hasse_gap_counts": gap_counts(hasse_pairs),
        "random_phase2_hasse_budget_gap_counts": gap_counts(random_phase2_hasse_budget),
        "random_phase3_hasse_budget_gap_counts": gap_counts(random_phase3_hasse_budget),
        "ext_random_phase1_overlap": len({pair_key(row) for row in ext_pairs} & {pair_key(row) for row in random_phase1_ext_budget}),
        "ext_random_phase2_overlap": len(ext_keys & phase2_random_keys),
        "phase1_random_phase2_random_overlap": len(phase1_random_keys & phase2_random_keys),
        "phase2_phase3_random_overlap": len(
            phase2_random_keys & {pair_key(row) for row in random_phase3_hasse_budget}
        ),
        **phase1_stats,
        **phase2_stats,
        **phase3_stats,
        "base_metadata": {
            "seed": base_metadata.get("seed"),
            "random_pair_seed": base_metadata.get("random_pair_seed"),
            "num_train_movies": base_metadata.get("num_train_movies"),
            "num_test_movies": base_metadata.get("num_test_movies"),
            "tags_per_movie": base_metadata.get("tags_per_movie"),
            "num_tiers": base_metadata.get("num_tiers"),
            "tiering": base_metadata.get("tiering"),
        },
    }
    (args.output_dir / "metadata_curriculum.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
