#!/usr/bin/env python3
"""Build final-stage Hasse+Aux pair files after a two-random-epoch warm start."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

EXPERIMENT_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENT_REPO / "common"))

from train_pairwise import load_model_and_tokenizer, score_items  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-pairs", type=str, default="pairs_eval_full.jsonl")
    parser.add_argument("--hasse-pairs", type=str, default="pairs_hasse_train.jsonl")
    parser.add_argument("--eval-pairs", type=str, default="pairs_test_heldout_movies_full.jsonl")
    parser.add_argument("--unc-quantile", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-overwrite", action="store_true")
    parser.add_argument(
        "--ext-only",
        action="store_true",
        help="Add only budget-matched Hasse+Ext files to an existing aux-pairs directory.",
    )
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


def summarize(values: list[float], prefix: str) -> dict[str, float | int]:
    if not values:
        return {f"{prefix}_count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_count": int(arr.size),
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_std": float(arr.std()),
        f"{prefix}_min": float(arr.min()),
        f"{prefix}_q25": float(np.quantile(arr, 0.25)),
        f"{prefix}_median": float(np.quantile(arr, 0.50)),
        f"{prefix}_q75": float(np.quantile(arr, 0.75)),
        f"{prefix}_max": float(arr.max()),
    }


def non_hasse_candidates(source_pairs: list[dict[str, Any]], hasse_pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    hasse_keys = {pair_key(row) for row in hasse_pairs}
    return [row for row in source_pairs if pair_key(row) not in hasse_keys]


def sample_random_by_movie(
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


def score_candidates(
    candidates: list[dict[str, Any]],
    items: list[dict[str, Any]],
    model_path: Path,
    local_files_only: bool,
    batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    needed = set()
    for row in candidates:
        needed.add((row["movie_id"], row["pos_tag_id"]))
        needed.add((row["movie_id"], row["neg_tag_id"]))
    scoring_items = [row for row in items if (row["movie_id"], row["tag_id"]) in needed]
    model_args = SimpleNamespace(
        model_name=str(model_path),
        local_files_only=local_files_only,
        use_lora=False,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_target_modules="query,value",
    )
    model, tokenizer = load_model_and_tokenizer(model_args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    scores = score_items(model, tokenizer, scoring_items, device, batch_size, max_length)
    scored: list[dict[str, Any]] = []
    for row in candidates:
        pos_score = scores[(row["movie_id"], row["pos_tag_id"])]
        neg_score = scores[(row["movie_id"], row["neg_tag_id"])]
        margin = pos_score - neg_score
        scored.append(
            {
                **row,
                "pos_score": pos_score,
                "neg_score": neg_score,
                "score_margin": margin,
                "abs_score_margin": abs(margin),
                "misranked": margin < 0.0,
            }
        )
    return scored


def select_aux(
    scored_candidates: list[dict[str, Any]], unc_quantile: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not 0.0 <= unc_quantile <= 1.0:
        raise ValueError("--unc-quantile must be in [0, 1].")

    rng = random.Random(seed)
    mis_selected: list[dict[str, Any]] = []
    unc_selected: list[dict[str, Any]] = []
    rnd_selected: list[dict[str, Any]] = []
    diagnostics_by_movie: dict[str, dict[str, Any]] = {}

    for movie_id, rows in sorted(group_by_movie(scored_candidates).items()):
        mis_pool = [row for row in rows if row["score_margin"] < 0.0]
        abs_values = np.asarray([row["abs_score_margin"] for row in rows], dtype=np.float64)
        epsilon = float(np.quantile(abs_values, unc_quantile)) if len(abs_values) else 0.0
        unc_pool = [row for row in rows if row["abs_score_margin"] <= epsilon]
        n = min(len(mis_pool), len(unc_pool))
        diagnostics_by_movie[movie_id] = {
            "num_candidates": len(rows),
            "num_mis_available": len(mis_pool),
            "num_unc_available": len(unc_pool),
            "matched_n": n,
            "unc_epsilon": epsilon,
        }
        if n == 0:
            continue

        mis_pool_sorted = sorted(mis_pool, key=lambda row: (row["score_margin"], pair_key(row)))
        unc_pool_sorted = sorted(unc_pool, key=lambda row: (row["abs_score_margin"], pair_key(row)))
        mis_selected.extend({**row, "aux_type": "mis"} for row in mis_pool_sorted[:n])
        unc_selected.extend({**row, "aux_type": "unc"} for row in unc_pool_sorted[:n])
        rnd_selected.extend({**row, "aux_type": "rnd"} for row in rng.sample(rows, n))

    diagnostics = {
        "num_movies": len(diagnostics_by_movie),
        "num_movies_with_matched_aux": sum(1 for row in diagnostics_by_movie.values() if row["matched_n"] > 0),
        "num_mis_available": sum(row["num_mis_available"] for row in diagnostics_by_movie.values()),
        "num_unc_available": sum(row["num_unc_available"] for row in diagnostics_by_movie.values()),
        "matched_n_total": sum(row["matched_n"] for row in diagnostics_by_movie.values()),
        "per_movie_example": dict(list(diagnostics_by_movie.items())[:5]),
    }
    return mis_selected, unc_selected, rnd_selected, diagnostics


def select_extreme_by_movie(
    candidates: list[dict[str, Any]],
    target_counts: dict[str, int],
) -> list[dict[str, Any]]:
    candidates_by_movie = group_by_movie(candidates)
    selected: list[dict[str, Any]] = []
    for movie_id, count in sorted(target_counts.items()):
        pool = candidates_by_movie.get(movie_id, [])
        if len(pool) < count:
            raise ValueError(f"Movie {movie_id} has {len(pool)} extreme candidates, need {count}.")
        pool_sorted = sorted(pool, key=lambda row: (-int(row["tier_gap"]), pair_key(row)))
        selected.extend({**row, "aux_type": "ext"} for row in pool_sorted[:count])
    return selected


def write_ext_only(args: argparse.Namespace) -> None:
    if not args.output_dir.exists():
        raise FileNotFoundError(f"Existing aux-pairs directory is required for --ext-only: {args.output_dir}")

    hasse_path = args.output_dir / "pairs_hasse_train.jsonl"
    unc_path = args.output_dir / "pairs_aux_unc.jsonl"
    scored_path = args.output_dir / "pairs_scored_non_hasse_candidates.jsonl"
    for path in [hasse_path, unc_path, scored_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing file required for --ext-only: {path}")

    hasse_pairs = read_jsonl(hasse_path)
    unc_pairs = read_jsonl(unc_path)
    candidates = read_jsonl(scored_path)
    ext_pairs = select_extreme_by_movie(candidates, count_by_movie(unc_pairs))

    write_jsonl(args.output_dir / "pairs_aux_ext.jsonl", ext_pairs)
    write_jsonl(args.output_dir / "pairs_hasse_ext_train.jsonl", [*hasse_pairs, *ext_pairs])

    metadata_path = args.output_dir / "metadata_aux.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata.update(
        {
            "num_aux_ext": len(ext_pairs),
            "num_hasse_ext_pairs": len(hasse_pairs) + len(ext_pairs),
            "hasse_ext_count_match": count_by_movie(ext_pairs) == count_by_movie(unc_pairs),
            "ext_gap_counts": gap_counts(ext_pairs),
            "ext_only_updated": True,
        }
    )
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.ext_only:
        write_ext_only(args)
        return

    if args.no_overwrite and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = read_jsonl(args.data_dir / "items.jsonl")
    source_pairs = read_jsonl(args.data_dir / args.source_pairs)
    hasse_pairs = read_jsonl(args.data_dir / args.hasse_pairs)
    eval_pairs = read_jsonl(args.data_dir / args.eval_pairs)
    phase1_random_path = args.data_dir / "pairs_random_phase1_train.jsonl"
    phase2_random_path = args.data_dir / "pairs_random_phase2_train.jsonl"
    phase1_random_pairs = read_jsonl(phase1_random_path) if phase1_random_path.exists() else []
    phase2_random_pairs = read_jsonl(phase2_random_path) if phase2_random_path.exists() else []
    candidates = non_hasse_candidates(source_pairs, hasse_pairs)
    scored = score_candidates(
        candidates,
        items,
        args.model_path,
        args.local_files_only,
        args.batch_size,
        args.max_length,
    )
    mis_pairs, unc_pairs, rnd_pairs, diagnostics = select_aux(scored, args.unc_quantile, args.seed)
    ext_pairs = select_extreme_by_movie(scored, count_by_movie(unc_pairs))
    hasse_counts = count_by_movie(hasse_pairs)
    aux_counts = count_by_movie(unc_pairs)
    hasse_aux_counts = {
        movie_id: hasse_counts.get(movie_id, 0) + aux_counts.get(movie_id, 0)
        for movie_id in sorted(set(hasse_counts) | set(aux_counts))
    }
    phase1_keys = {pair_key(row) for row in phase1_random_pairs}
    phase2_keys = {pair_key(row) for row in phase2_random_pairs}
    random_hasse_aux_budget_pairs, random_baseline_stats = sample_random_by_movie(
        source_pairs,
        hasse_aux_counts,
        random.Random(args.seed + 100000),
        "phase3_hasse_aux_budget",
        excluded_keys=phase1_keys | phase2_keys,
    )

    write_jsonl(args.output_dir / "items.jsonl", items)
    write_jsonl(args.output_dir / "pairs_test_heldout_movies_full.jsonl", eval_pairs)
    write_jsonl(args.output_dir / "pairs_hasse_train.jsonl", hasse_pairs)
    write_jsonl(args.output_dir / "pairs_scored_non_hasse_candidates.jsonl", scored)
    write_jsonl(args.output_dir / "pairs_random_hasse_aux_budget_train.jsonl", random_hasse_aux_budget_pairs)
    for name, aux_pairs in [("mis", mis_pairs), ("unc", unc_pairs), ("rnd", rnd_pairs), ("ext", ext_pairs)]:
        write_jsonl(args.output_dir / f"pairs_aux_{name}.jsonl", aux_pairs)
        write_jsonl(args.output_dir / f"pairs_hasse_{name}_train.jsonl", [*hasse_pairs, *aux_pairs])

    metadata = {
        "data_dir": str(args.data_dir),
        "model_path": str(args.model_path),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "unc_quantile": args.unc_quantile,
        "num_items": len(items),
        "num_source_pairs": len(source_pairs),
        "num_hasse_pairs": len(hasse_pairs),
        "num_candidates_non_hasse": len(candidates),
        "num_aux_mis": len(mis_pairs),
        "num_aux_unc": len(unc_pairs),
        "num_aux_rnd": len(rnd_pairs),
        "num_aux_ext": len(ext_pairs),
        "num_hasse_mis_pairs": len(hasse_pairs) + len(mis_pairs),
        "num_hasse_unc_pairs": len(hasse_pairs) + len(unc_pairs),
        "num_hasse_rnd_pairs": len(hasse_pairs) + len(rnd_pairs),
        "num_hasse_ext_pairs": len(hasse_pairs) + len(ext_pairs),
        "num_random_hasse_aux_budget_pairs": len(random_hasse_aux_budget_pairs),
        "random_hasse_aux_budget_count_match": count_by_movie(random_hasse_aux_budget_pairs) == hasse_aux_counts,
        "hasse_ext_count_match": count_by_movie(ext_pairs) == aux_counts,
        "phase1_random_random_hasse_aux_budget_overlap": len(
            phase1_keys & {pair_key(row) for row in random_hasse_aux_budget_pairs}
        ),
        "phase2_random_random_hasse_aux_budget_overlap": len(
            phase2_keys & {pair_key(row) for row in random_hasse_aux_budget_pairs}
        ),
        "mis_gap_counts": gap_counts(mis_pairs),
        "unc_gap_counts": gap_counts(unc_pairs),
        "rnd_gap_counts": gap_counts(rnd_pairs),
        "ext_gap_counts": gap_counts(ext_pairs),
        "random_hasse_aux_budget_gap_counts": gap_counts(random_hasse_aux_budget_pairs),
        **summarize([row["score_margin"] for row in scored], "candidate_score_margin"),
        **summarize([row["abs_score_margin"] for row in scored], "candidate_abs_score_margin"),
        **summarize([row["score_margin"] for row in mis_pairs], "mis_score_margin"),
        **summarize([row["abs_score_margin"] for row in unc_pairs], "unc_abs_score_margin"),
        **diagnostics,
        **random_baseline_stats,
    }
    (args.output_dir / "metadata_aux.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
