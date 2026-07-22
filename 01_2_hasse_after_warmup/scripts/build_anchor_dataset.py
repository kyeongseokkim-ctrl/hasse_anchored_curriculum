#!/usr/bin/env python3
"""Build pair files for the anchor experiment.

This script starts from a base MovieLens pair dataset produced by
Hasse_experiments/common/build_dataset.py and creates the pair files used by the
anchor experiment:

    1Rnd -> 1Rnd
    1Rnd -> 1Hasse

Both random phases are sampled per movie with the same budget as the Hasse set
for that movie. The two random phases are sampled independently.
"""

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
    parser.add_argument("--phase1-random-seed", type=int, default=None)
    parser.add_argument("--phase2-random-seed", type=int, default=None)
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


def sample_random_like_hasse(
    source_pairs: list[dict[str, Any]],
    hasse_pairs: list[dict[str, Any]],
    rng: random.Random,
    label: str,
    excluded_keys: set[tuple[str, str, str]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_by_movie = group_by_movie(source_pairs)
    hasse_counts = count_by_movie(hasse_pairs)
    excluded_keys = excluded_keys or set()

    sampled: list[dict[str, Any]] = []
    fallback_movies: list[str] = []
    for movie_id, count in sorted(hasse_counts.items()):
        pool = source_by_movie[movie_id]
        filtered_pool = [row for row in pool if pair_key(row) not in excluded_keys]
        if len(filtered_pool) >= count:
            pool = filtered_pool
        else:
            fallback_movies.append(movie_id)
        if len(pool) < count:
            raise ValueError(f"Movie {movie_id} has {len(pool)} source pairs, need {count}.")
        sampled.extend(
            {**row, "random_matched_to": label, "movie_count_matched": True}
            for row in rng.sample(pool, count)
        )

    return sampled, {
        f"{label}_fallback_movies": fallback_movies,
        f"num_{label}_fallback_movies": len(fallback_movies),
    }


def main() -> None:
    args = parse_args()
    if args.no_overwrite and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    phase1_seed = args.seed if args.phase1_random_seed is None else args.phase1_random_seed
    phase2_seed = args.seed + 100000 if args.phase2_random_seed is None else args.phase2_random_seed

    items = read_jsonl(args.base_data_dir / "items.jsonl")
    source_pairs = read_jsonl(args.base_data_dir / args.source_pairs)
    hasse_pairs = read_jsonl(args.base_data_dir / args.hasse_pairs)
    eval_pairs = read_jsonl(args.base_data_dir / args.eval_pairs)
    base_metadata = read_json(args.base_data_dir / "metadata.json")

    phase1_random, phase1_stats = sample_random_like_hasse(
        source_pairs,
        hasse_pairs,
        random.Random(phase1_seed),
        "phase1_hasse_budget",
    )
    phase1_keys = {pair_key(row) for row in phase1_random}
    phase2_random, phase2_stats = sample_random_like_hasse(
        source_pairs,
        hasse_pairs,
        random.Random(phase2_seed),
        "phase2_hasse_budget",
        excluded_keys=phase1_keys,
    )

    write_jsonl(args.output_dir / "items.jsonl", items)
    write_jsonl(args.output_dir / "pairs_hasse_train.jsonl", hasse_pairs)
    write_jsonl(args.output_dir / "pairs_random_phase1_train.jsonl", phase1_random)
    write_jsonl(args.output_dir / "pairs_random_phase2_hasse_budget_train.jsonl", phase2_random)
    write_jsonl(args.output_dir / "pairs_test_heldout_movies_full.jsonl", eval_pairs)
    write_jsonl(args.output_dir / "pairs_eval_full.jsonl", source_pairs)

    hasse_by_movie = count_by_movie(hasse_pairs)
    phase1_by_movie = count_by_movie(phase1_random)
    phase2_by_movie = count_by_movie(phase2_random)
    metadata: dict[str, Any] = {
        "base_data_dir": str(args.base_data_dir),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "phase1_random_seed": phase1_seed,
        "phase2_random_seed": phase2_seed,
        "source_pairs": args.source_pairs,
        "hasse_pairs": args.hasse_pairs,
        "eval_pairs": args.eval_pairs,
        "num_items": len(items),
        "num_source_pairs": len(source_pairs),
        "num_hasse_pairs": len(hasse_pairs),
        "num_phase1_random_pairs": len(phase1_random),
        "num_phase2_random_pairs": len(phase2_random),
        "num_eval_pairs": len(eval_pairs),
        "phase1_random_hasse_count_match": phase1_by_movie == hasse_by_movie,
        "phase2_random_hasse_count_match": phase2_by_movie == hasse_by_movie,
        "phase1_phase2_random_overlap": len(phase1_keys & {pair_key(row) for row in phase2_random}),
        "hasse_gap_counts": gap_counts(hasse_pairs),
        "phase1_random_gap_counts": gap_counts(phase1_random),
        "phase2_random_gap_counts": gap_counts(phase2_random),
        "base_metadata": {
            "seed": base_metadata.get("seed"),
            "random_pair_seed": base_metadata.get("random_pair_seed"),
            "num_train_movies": base_metadata.get("num_train_movies"),
            "num_test_movies": base_metadata.get("num_test_movies"),
            "tags_per_movie": base_metadata.get("tags_per_movie"),
            "num_tiers": base_metadata.get("num_tiers"),
            "tiering": base_metadata.get("tiering"),
        },
        **phase1_stats,
        **phase2_stats,
    }
    (args.output_dir / "metadata_anchor.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
