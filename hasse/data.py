"""Build the shared MovieLens comparison graph used by every experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import ROOT, display_path, load_config


ITEMS_FILE = "items.jsonl"
TRAIN_FILE = "train.jsonl"
TEST_FILE = "test.jsonl"
META_FILE = "meta.json"
SOURCE_FILES = ("movies.csv", "genome-tags.csv", "genome-scores.csv")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSON-lines file into memory."""

    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write rows as UTF-8 JSON lines."""

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_year(title: str) -> str:
    matches = re.findall(r"\((\d{4})\)", title)
    return matches[-1] if matches else ""


def load_movies(path: Path) -> dict[str, dict[str, str]]:
    movies: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            movies[row["movieId"]] = {
                "movie_id": row["movieId"],
                "title": row["title"],
                "genres": row["genres"],
                "year": extract_year(row["title"]),
            }
    return movies


def load_tags(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["tagId"]: row["tag"] for row in csv.DictReader(handle)}


def genome_movie_ids(path: Path) -> list[str]:
    """Return movie IDs in their first-occurrence order in genome-scores.csv."""

    movie_ids: list[str] = []
    previous: str | None = None
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            movie_id = row["movieId"]
            if movie_id != previous:
                movie_ids.append(movie_id)
                previous = movie_id
    return movie_ids


def load_scores(
    path: Path,
    selected_movie_ids: set[str],
    expected_tags_per_movie: int,
) -> dict[str, list[tuple[str, float]]]:
    """Stream scores and retain only the selected movies."""

    scores: dict[str, list[tuple[str, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            movie_id = row["movieId"]
            if movie_id in selected_movie_ids:
                scores[movie_id].append((row["tagId"], float(row["relevance"])))
                if (
                    len(scores) == len(selected_movie_ids)
                    and all(len(values) >= expected_tags_per_movie for values in scores.values())
                ):
                    break
    missing = sorted(selected_movie_ids - scores.keys(), key=int)
    incomplete = sorted(
        (movie_id for movie_id, values in scores.items() if len(values) < expected_tags_per_movie),
        key=int,
    )
    if missing or incomplete:
        raise ValueError(
            f"Incomplete Tag Genome scores: missing={missing}, incomplete={incomplete}"
        )
    return dict(scores)


def tier_sizes(total: int, tiers: int) -> list[int]:
    if tiers < 1 or total < tiers:
        raise ValueError("tiers must be positive and no greater than total")
    base, remainder = divmod(total, tiers)
    return [base + (index < remainder) for index in range(tiers)]


def quantile_thresholds(
    scores_by_movie: dict[str, list[tuple[str, float]]],
    train_movie_ids: list[str],
    tiers: int,
) -> list[float]:
    values = np.asarray(
        [score for movie_id in train_movie_ids for _, score in scores_by_movie[movie_id]],
        dtype=np.float64,
    )
    thresholds = np.quantile(values, np.linspace(0.0, 1.0, tiers + 1)).tolist()
    thresholds[0], thresholds[-1] = 0.0, 1.0
    return [float(value) for value in thresholds]


def threshold_tiers(
    tag_scores: list[tuple[str, float]],
    thresholds: list[float],
) -> dict[int, list[tuple[str, float]]]:
    tiers = len(thresholds) - 1
    result: dict[int, list[tuple[str, float]]] = {tier: [] for tier in range(tiers)}
    for tag_id, relevance in tag_scores:
        low_tier = int(np.searchsorted(thresholds, relevance, side="right") - 1)
        low_tier = max(0, min(tiers - 1, low_tier))
        result[tiers - 1 - low_tier].append((tag_id, relevance))
    for values in result.values():
        values.sort(key=lambda item: (-item[1], int(item[0])))
    return result


def sample_tags(
    tiers: dict[int, list[tuple[str, float]]],
    total: int,
    rng: random.Random,
) -> dict[int, list[tuple[str, float]]]:
    selected: dict[int, list[tuple[str, float]]] = {}
    for tier, size in enumerate(tier_sizes(total, len(tiers))):
        candidates = tiers[tier]
        if len(candidates) < size:
            raise ValueError(f"Tier {tier} has {len(candidates)} tags; {size} are required")
        selected[tier] = rng.sample(candidates, size)
    return selected


def item_text(movie: dict[str, str], tag: str) -> str:
    return f"title: {movie['title']} genres: {movie['genres']} tag: {tag}"


def comparison_pairs(
    movie_id: str,
    selected: dict[int, list[tuple[str, float]]],
) -> list[dict[str, Any]]:
    """Materialize every cross-tier comparison for one movie."""

    rows: list[dict[str, Any]] = []
    for pos_tier in sorted(selected):
        for neg_tier in sorted(selected):
            if pos_tier >= neg_tier:
                continue
            for pos_tag_id, pos_relevance in selected[pos_tier]:
                for neg_tag_id, neg_relevance in selected[neg_tier]:
                    rows.append(
                        {
                            "movie_id": movie_id,
                            "pos_tag_id": pos_tag_id,
                            "neg_tag_id": neg_tag_id,
                            "pos_tier": pos_tier,
                            "neg_tier": neg_tier,
                            "tier_gap": neg_tier - pos_tier,
                            "pos_relevance": pos_relevance,
                            "neg_relevance": neg_relevance,
                        }
                    )
    return rows


def _validate_source(source: Path) -> None:
    missing = [name for name in SOURCE_FILES if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing MovieLens files under {source}: {', '.join(missing)}")


def build(
    source: Path,
    output: Path,
    *,
    seed: int,
    options: dict[str, Any],
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build one data-seed split and return its metadata."""

    _validate_source(source)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"Output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    train_count = int(options["train_movies"])
    test_count = int(options["test_movies"])
    tags_per_movie = int(options["tags_per_movie"])
    num_tiers = int(options["tiers"])
    if tags_per_movie < num_tiers:
        raise ValueError("tags_per_movie must be at least the number of tiers")

    rng = random.Random(seed)
    movies = load_movies(source / "movies.csv")
    tags = load_tags(source / "genome-tags.csv")
    available = [
        movie_id
        for movie_id in genome_movie_ids(source / "genome-scores.csv")
        if movie_id in movies
    ]
    if train_count + test_count > len(available):
        raise ValueError(f"Requested {train_count + test_count} movies; only {len(available)} exist")

    train_movie_ids = rng.sample(available, train_count)
    train_set = set(train_movie_ids)
    test_movie_ids = rng.sample(
        [movie_id for movie_id in available if movie_id not in train_set],
        test_count,
    )
    selected_movie_ids = [*train_movie_ids, *test_movie_ids]
    scores = load_scores(source / "genome-scores.csv", set(selected_movie_ids), len(tags))
    thresholds = quantile_thresholds(scores, train_movie_ids, num_tiers)

    items: list[dict[str, Any]] = []
    train_pairs: list[dict[str, Any]] = []
    test_pairs: list[dict[str, Any]] = []
    per_movie: dict[str, dict[str, int | str]] = {}

    for movie_id in selected_movie_ids:
        split = "train_movie" if movie_id in train_set else "test_movie"
        tiers = threshold_tiers(scores[movie_id], thresholds)
        selected = sample_tags(tiers, tags_per_movie, rng)
        movie = movies[movie_id]
        for tier, tier_tags in selected.items():
            for tag_id, relevance in tier_tags:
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
                        "text": item_text(movie, tag),
                    }
                )
        pairs = comparison_pairs(movie_id, selected)
        if split == "train_movie":
            train_pairs.extend(pairs)
        else:
            test_pairs.extend(pairs)
        per_movie[movie_id] = {
            "split": split,
            "items": sum(map(len, selected.values())),
            "pairs": len(pairs),
            "hasse_pairs": sum(int(row["tier_gap"]) == 1 for row in pairs),
        }

    paths = {
        "items": output / ITEMS_FILE,
        "train": output / TRAIN_FILE,
        "test": output / TEST_FILE,
    }
    write_jsonl(paths["items"], items)
    write_jsonl(paths["train"], train_pairs)
    write_jsonl(paths["test"], test_pairs)

    train_gap_counts = Counter(str(row["tier_gap"]) for row in train_pairs)
    test_gap_counts = Counter(str(row["tier_gap"]) for row in test_pairs)
    metadata: dict[str, Any] = {
        "schema": 1,
        "source": display_path(source),
        "seed": seed,
        **options,
        "train_movie_ids": train_movie_ids,
        "test_movie_ids": test_movie_ids,
        "quantile_thresholds": thresholds,
        "counts": {
            "items": len(items),
            "train_pairs": len(train_pairs),
            "test_pairs": len(test_pairs),
            "train_hasse_pairs": sum(int(row["tier_gap"]) == 1 for row in train_pairs),
            "test_hasse_pairs": sum(int(row["tier_gap"]) == 1 for row in test_pairs),
        },
        "train_gap_counts": dict(sorted(train_gap_counts.items(), key=lambda item: int(item[0]))),
        "test_gap_counts": dict(sorted(test_gap_counts.items(), key=lambda item: int(item[0]))),
        "sha256": {name: sha256(path) for name, path in paths.items()},
        "per_movie": per_movie,
    }
    (output / META_FILE).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def _seed_list(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    return seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted MovieLens 25M directory")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "movie")
    parser.add_argument("--seeds", type=_seed_list, default=[41, 42, 43, 44])
    parser.add_argument("--config", choices=("scratch", "warmup", "base", "aux", "anchor", "full"), default="base")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    options = load_config(args.config)["data"]
    for seed in args.seeds:
        output = args.out / f"d{seed}"
        metadata = build(args.source, output, seed=seed, options=options, overwrite=args.overwrite)
        print(
            f"d{seed}: {metadata['counts']['train_pairs']:,} train, "
            f"{metadata['counts']['test_pairs']:,} test pairs -> {display_path(output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
