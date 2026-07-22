#!/usr/bin/env python3
"""Build MovieLens Tag Genome preference pairs for Hasse-vs-random tests."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml25m-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="If set, write outputs under output-dir/run-name/seed_<seed>.",
    )
    parser.add_argument(
        "--no-overwrite",
        action="store_true",
        help="Fail if the resolved output directory already contains files.",
    )
    parser.add_argument(
        "--num-movies",
        "--num-x",
        "--num-train-movies",
        dest="num_movies",
        type=int,
        default=50,
        help="Number of train prompt movies x.",
    )
    parser.add_argument("--num-test-movies", type=int, default=20)
    parser.add_argument("--tags-per-movie", type=int, default=100)
    parser.add_argument("--num-tiers", type=int, default=10)
    parser.add_argument(
        "--tiering",
        choices=["global_quantile", "rank"],
        default="global_quantile",
        help="How to assign relevance tiers. global_quantile uses train-movie relevance quantile thresholds.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--random-pair-seed",
        type=int,
        default=None,
        help="Seed used only for the matched random-pair baseline. Defaults to --seed.",
    )
    parser.add_argument(
        "--movie-sampling",
        choices=["random", "popular_genome_order"],
        default="random",
        help="How to choose movies from the genome-covered movie set.",
    )
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> None:
    args.output_root = str(args.output_dir)
    if args.run_name:
        args.output_dir = args.output_dir / args.run_name / f"seed_{args.seed}"
    if args.no_overwrite and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")


def load_movies(path: Path) -> dict[str, dict[str, str]]:
    movies: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            movies[row["movieId"]] = {
                "movie_id": row["movieId"],
                "title": row["title"],
                "genres": row["genres"],
                "year": extract_year(row["title"]),
            }
    return movies


def extract_year(title: str) -> str:
    matches = re.findall(r"\((\d{4})\)", title)
    return matches[-1] if matches else ""


def load_genome_tags(path: Path) -> dict[str, str]:
    tags: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tags[row["tagId"]] = row["tag"]
    return tags


def collect_genome_movie_ids(path: Path) -> list[str]:
    movie_ids: list[str] = []
    previous = None
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            movie_id = row["movieId"]
            if movie_id != previous:
                movie_ids.append(movie_id)
                previous = movie_id
    return movie_ids


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tier_sizes(total: int, tiers: int) -> list[int]:
    base = total // tiers
    remainder = total % tiers
    return [base + (1 if i < remainder else 0) for i in range(tiers)]


def assign_tiers_by_rank(
    tag_scores: list[tuple[str, float]], num_tiers: int
) -> dict[int, list[tuple[str, float]]]:
    sorted_scores = sorted(tag_scores, key=lambda x: (-x[1], int(x[0])))
    sizes = tier_sizes(len(sorted_scores), num_tiers)
    tiers: dict[int, list[tuple[str, float]]] = {}
    start = 0
    for tier, size in enumerate(sizes):
        tiers[tier] = sorted_scores[start : start + size]
        start += size
    return tiers


def assign_tiers_by_global_thresholds(
    tag_scores: list[tuple[str, float]], thresholds: list[float]
) -> dict[int, list[tuple[str, float]]]:
    num_tiers = len(thresholds) - 1
    tiers: dict[int, list[tuple[str, float]]] = {tier: [] for tier in range(num_tiers)}
    for tag_id, relevance in tag_scores:
        low_tier = int(np.searchsorted(thresholds, relevance, side="right") - 1)
        low_tier = max(0, min(num_tiers - 1, low_tier))
        tier = num_tiers - 1 - low_tier
        tiers[tier].append((tag_id, relevance))
    for tier in tiers:
        tiers[tier].sort(key=lambda x: (-x[1], int(x[0])))
    return tiers


def global_quantile_thresholds_from_scores(
    score_by_movie: dict[str, list[tuple[str, float]]],
    movie_ids: list[str],
    num_tiers: int,
) -> list[float]:
    values = [
        relevance
        for movie_id in movie_ids
        for _, relevance in score_by_movie[movie_id]
    ]
    values_array = np.asarray(values, dtype=np.float64)
    thresholds = np.quantile(values_array, np.linspace(0.0, 1.0, num_tiers + 1)).tolist()
    thresholds[0] = 0.0
    thresholds[-1] = 1.0
    return [float(x) for x in thresholds]


def sample_balanced_tags(
    tiers: dict[int, list[tuple[str, float]]],
    tags_per_movie: int,
    rng: random.Random,
) -> dict[int, list[tuple[str, float]]]:
    sizes = tier_sizes(tags_per_movie, len(tiers))
    selected: dict[int, list[tuple[str, float]]] = {}
    for tier, size in enumerate(sizes):
        candidates = tiers[tier]
        if len(candidates) < size:
            raise ValueError(f"Tier {tier} has {len(candidates)} tags, need {size}.")
        selected[tier] = rng.sample(candidates, size)
    return selected


def make_item_text(movie: dict[str, str], tag: str) -> str:
    return f"title: {movie['title']} genres: {movie['genres']} tag: {tag}"


def make_pairs_for_movie(
    movie_id: str,
    selected: dict[int, list[tuple[str, float]]],
    rng: random.Random,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    hasse: list[dict[str, Any]] = []
    full: list[dict[str, Any]] = []

    for pos_tier in sorted(selected):
        for neg_tier in sorted(selected):
            if pos_tier >= neg_tier:
                continue
            for pos_tag_id, pos_rel in selected[pos_tier]:
                for neg_tag_id, neg_rel in selected[neg_tier]:
                    row = {
                        "movie_id": movie_id,
                        "pos_tag_id": pos_tag_id,
                        "neg_tag_id": neg_tag_id,
                        "pos_tier": pos_tier,
                        "neg_tier": neg_tier,
                        "tier_gap": neg_tier - pos_tier,
                        "pos_relevance": pos_rel,
                        "neg_relevance": neg_rel,
                    }
                    full.append(row)
                    if neg_tier - pos_tier == 1:
                        hasse.append(row)

    hasse_keys = {(row["movie_id"], row["pos_tag_id"], row["neg_tag_id"]) for row in hasse}
    non_hasse = [
        row
        for row in full
        if (row["movie_id"], row["pos_tag_id"], row["neg_tag_id"]) not in hasse_keys
    ]
    if len(non_hasse) < len(hasse):
        raise ValueError(
            f"Movie {movie_id} has {len(non_hasse)} non-Hasse pairs, need {len(hasse)}."
        )

    random_full = rng.sample(full, len(hasse))
    random_non_hasse = rng.sample(non_hasse, len(hasse))
    return hasse, random_full, random_non_hasse, full


def pair_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return row["movie_id"], row["pos_tag_id"], row["neg_tag_id"]


def without_pairs(
    full_pairs: list[dict[str, Any]], excluded_pairs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    excluded = {pair_key(row) for row in excluded_pairs}
    return [row for row in full_pairs if pair_key(row) not in excluded]


def stream_selected_movie_scores(
    genome_scores_path: Path, selected_movie_ids: set[str], expected_tags_per_movie: int
) -> dict[str, list[tuple[str, float]]]:
    scores: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with genome_scores_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            movie_id = row["movieId"]
            if movie_id in selected_movie_ids:
                scores[movie_id].append((row["tagId"], float(row["relevance"])))
                if (
                    len(scores) == len(selected_movie_ids)
                    and all(len(v) >= expected_tags_per_movie for v in scores.values())
                ):
                    break
    return dict(scores)


def main() -> None:
    args = parse_args()
    resolve_output_dir(args)
    if args.tags_per_movie < args.num_tiers:
        raise ValueError("--tags-per-movie must be at least --num-tiers.")

    rng = random.Random(args.seed)
    random_pair_rng = random.Random(args.seed if args.random_pair_seed is None else args.random_pair_seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    movies = load_movies(args.ml25m_dir / "movies.csv")
    tags = load_genome_tags(args.ml25m_dir / "genome-tags.csv")
    genome_movie_ids_all = collect_genome_movie_ids(args.ml25m_dir / "genome-scores.csv")
    genome_movie_ids = [
        movie_id
        for movie_id in genome_movie_ids_all
        if movie_id in movies
    ]
    total_requested_movies = args.num_movies + args.num_test_movies
    if total_requested_movies > len(genome_movie_ids):
        raise ValueError(
            f"Requested {total_requested_movies} movies, only {len(genome_movie_ids)} available."
        )

    if args.movie_sampling == "random":
        train_movie_ids = rng.sample(genome_movie_ids, args.num_movies)
        remaining_movie_ids = [movie_id for movie_id in genome_movie_ids if movie_id not in set(train_movie_ids)]
        test_movie_ids = rng.sample(remaining_movie_ids, args.num_test_movies)
    else:
        train_movie_ids = genome_movie_ids[: args.num_movies]
        test_movie_ids = genome_movie_ids[args.num_movies : total_requested_movies]

    selected_movie_ids = train_movie_ids + test_movie_ids
    selected_movie_id_set = set(selected_movie_ids)
    score_by_movie = stream_selected_movie_scores(
        args.ml25m_dir / "genome-scores.csv", selected_movie_id_set, len(tags)
    )
    global_thresholds = (
        global_quantile_thresholds_from_scores(score_by_movie, train_movie_ids, args.num_tiers)
        if args.tiering == "global_quantile"
        else None
    )

    items: list[dict[str, Any]] = []
    hasse_pairs: list[dict[str, Any]] = []
    random_full_pairs: list[dict[str, Any]] = []
    random_non_hasse_pairs: list[dict[str, Any]] = []
    eval_pairs_train_full: list[dict[str, Any]] = []
    hasse_test_heldout_pairs: list[dict[str, Any]] = []
    random_full_test_heldout_pairs: list[dict[str, Any]] = []
    random_non_hasse_test_heldout_pairs: list[dict[str, Any]] = []
    test_movie_pairs_full: list[dict[str, Any]] = []
    per_movie_counts: dict[str, dict[str, int]] = {}

    for movie_id in selected_movie_ids:
        split = "train_movie" if movie_id in set(train_movie_ids) else "test_movie"
        tag_scores = score_by_movie[movie_id]
        if args.tiering == "global_quantile":
            assert global_thresholds is not None
            tiers = assign_tiers_by_global_thresholds(tag_scores, global_thresholds)
        else:
            tiers = assign_tiers_by_rank(tag_scores, args.num_tiers)
        selected = sample_balanced_tags(tiers, args.tags_per_movie, rng)

        for tier, tier_tags in selected.items():
            for tag_id, relevance in tier_tags:
                movie = movies[movie_id]
                tag = tags[tag_id]
                items.append(
                    {
                        "movie_id": movie_id,
                        "title": movie["title"],
                        "genres": movie["genres"],
                        "year": movie["year"],
                        "tag_id": tag_id,
                        "tag": tag,
                        "tier": tier,
                        "relevance": relevance,
                        "split": split,
                        "text": make_item_text(movie, tag),
                    }
                )

        movie_hasse, movie_random_full, movie_random_non_hasse, movie_full = make_pairs_for_movie(
            movie_id, selected, random_pair_rng
        )
        if split == "train_movie":
            movie_hasse_test = without_pairs(movie_full, movie_hasse)
            movie_random_full_test = without_pairs(movie_full, movie_random_full)
            movie_random_non_hasse_test = without_pairs(movie_full, movie_random_non_hasse)
            hasse_pairs.extend(movie_hasse)
            random_full_pairs.extend(movie_random_full)
            random_non_hasse_pairs.extend(movie_random_non_hasse)
            eval_pairs_train_full.extend(movie_full)
            hasse_test_heldout_pairs.extend(movie_hasse_test)
            random_full_test_heldout_pairs.extend(movie_random_full_test)
            random_non_hasse_test_heldout_pairs.extend(movie_random_non_hasse_test)
        else:
            movie_hasse_test = []
            movie_random_full_test = []
            movie_random_non_hasse_test = []
            test_movie_pairs_full.extend(movie_full)

        per_movie_counts[movie_id] = {
            "split": split,
            "items": sum(len(v) for v in selected.values()),
            "hasse_pairs": len(movie_hasse),
            "random_full_pairs": len(movie_random_full),
            "random_non_hasse_pairs": len(movie_random_non_hasse),
            "eval_pairs_full": len(movie_full),
            "hasse_test_heldout_pairs": len(movie_hasse_test),
            "random_full_test_heldout_pairs": len(movie_random_full_test),
            "random_non_hasse_test_heldout_pairs": len(movie_random_non_hasse_test),
        }

    write_jsonl(args.output_dir / "items.jsonl", items)
    write_jsonl(args.output_dir / "pairs_hasse_train.jsonl", hasse_pairs)
    write_jsonl(args.output_dir / "pairs_random_full_train.jsonl", random_full_pairs)
    write_jsonl(args.output_dir / "pairs_random_non_hasse_train.jsonl", random_non_hasse_pairs)
    write_jsonl(args.output_dir / "pairs_random_train.jsonl", random_full_pairs)
    write_jsonl(args.output_dir / "pairs_eval_full.jsonl", eval_pairs_train_full)
    write_jsonl(args.output_dir / "pairs_hasse_test_heldout_pairs.jsonl", hasse_test_heldout_pairs)
    write_jsonl(args.output_dir / "pairs_random_full_test_heldout_pairs.jsonl", random_full_test_heldout_pairs)
    write_jsonl(
        args.output_dir / "pairs_random_non_hasse_test_heldout_pairs.jsonl",
        random_non_hasse_test_heldout_pairs,
    )
    write_jsonl(args.output_dir / "pairs_random_test_heldout_pairs.jsonl", random_full_test_heldout_pairs)
    write_jsonl(args.output_dir / "pairs_test_heldout_movies_full.jsonl", test_movie_pairs_full)

    train_eval_gap_counts = Counter(str(row["tier_gap"]) for row in eval_pairs_train_full)
    hasse_test_gap_counts = Counter(str(row["tier_gap"]) for row in hasse_test_heldout_pairs)
    random_full_test_gap_counts = Counter(str(row["tier_gap"]) for row in random_full_test_heldout_pairs)
    random_non_hasse_test_gap_counts = Counter(
        str(row["tier_gap"]) for row in random_non_hasse_test_heldout_pairs
    )
    test_movie_gap_counts = Counter(str(row["tier_gap"]) for row in test_movie_pairs_full)
    random_full_hasse_overlap = len({pair_key(row) for row in random_full_pairs} & {pair_key(row) for row in hasse_pairs})
    random_non_hasse_hasse_overlap = len(
        {pair_key(row) for row in random_non_hasse_pairs} & {pair_key(row) for row in hasse_pairs}
    )
    metadata = {
        "ml25m_dir": str(args.ml25m_dir),
        "seed": args.seed,
        "random_pair_seed": args.seed if args.random_pair_seed is None else args.random_pair_seed,
        "num_train_movies": args.num_movies,
        "num_test_movies": args.num_test_movies,
        "tags_per_movie": args.tags_per_movie,
        "num_tiers": args.num_tiers,
        "tiering": args.tiering,
        "tiering_threshold_source": "train_movies" if args.tiering == "global_quantile" else None,
        "global_quantile_thresholds": global_thresholds,
        "train_movie_ids": train_movie_ids,
        "test_movie_ids": test_movie_ids,
        "num_items": len(items),
        "num_hasse_pairs": len(hasse_pairs),
        "num_random_full_pairs": len(random_full_pairs),
        "num_random_non_hasse_pairs": len(random_non_hasse_pairs),
        "num_random_pairs": len(random_full_pairs),
        "random_full_hasse_overlap": random_full_hasse_overlap,
        "random_non_hasse_hasse_overlap": random_non_hasse_hasse_overlap,
        "num_eval_pairs_train_full": len(eval_pairs_train_full),
        "num_hasse_test_heldout_pairs": len(hasse_test_heldout_pairs),
        "num_random_full_test_heldout_pairs": len(random_full_test_heldout_pairs),
        "num_random_non_hasse_test_heldout_pairs": len(random_non_hasse_test_heldout_pairs),
        "num_random_test_heldout_pairs": len(random_full_test_heldout_pairs),
        "num_test_movie_pairs_full": len(test_movie_pairs_full),
        "train_eval_tier_gap_counts": dict(sorted(train_eval_gap_counts.items(), key=lambda x: int(x[0]))),
        "hasse_test_tier_gap_counts": dict(sorted(hasse_test_gap_counts.items(), key=lambda x: int(x[0]))),
        "random_full_test_tier_gap_counts": dict(
            sorted(random_full_test_gap_counts.items(), key=lambda x: int(x[0]))
        ),
        "random_non_hasse_test_tier_gap_counts": dict(
            sorted(random_non_hasse_test_gap_counts.items(), key=lambda x: int(x[0]))
        ),
        "random_test_tier_gap_counts": dict(
            sorted(random_full_test_gap_counts.items(), key=lambda x: int(x[0]))
        ),
        "test_movie_tier_gap_counts": dict(sorted(test_movie_gap_counts.items(), key=lambda x: int(x[0]))),
        "per_movie_counts_example": dict(list(per_movie_counts.items())[:5]),
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
