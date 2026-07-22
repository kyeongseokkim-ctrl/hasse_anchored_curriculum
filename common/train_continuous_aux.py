#!/usr/bin/env python3
"""Continuous Hasse+Aux training with in-memory auxiliary construction."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_pairwise import (  # noqa: E402
    PairDataset,
    evaluate,
    load_model_and_tokenizer,
    make_pair_collate,
    model_scores,
    pairwise_loss,
    read_jsonl,
    score_items,
    set_seed,
)


CONDITIONS = ("unc", "mis", "rnd", "ext", "rnd_rnd")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--source-pairs", type=str, default="pairs_eval_full.jsonl")
    parser.add_argument("--hasse-pairs", type=str, default="pairs_hasse_train.jsonl")
    parser.add_argument("--phase1-pairs", type=str, default="pairs_random_phase1_train.jsonl")
    parser.add_argument("--eval-pairs", type=str, default="pairs_test_heldout_movies_full.jsonl")
    parser.add_argument("--model-name", type=str, default="roberta-base")
    parser.add_argument("--phase1-epochs", type=int, default=1)
    parser.add_argument("--phase2-epochs", type=int, default=1)
    parser.add_argument("--unc-quantile", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-eval-pairs", type=int, default=0)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--intermediate-max-eval-pairs", type=int, default=0)
    parser.add_argument("--intermediate-skip-ranking-metrics", action="store_true")
    parser.add_argument("--skip-ranking-metrics", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="query,value")
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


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


def estimate_aux_count_by_unc_quantile(
    source_pairs: list[dict[str, Any]],
    hasse_pairs: list[dict[str, Any]],
    unc_quantile: float,
) -> int:
    """Estimate the matched Aux budget before model-dependent scoring is available."""
    candidates = non_hasse_candidates(source_pairs, hasse_pairs)
    total = 0
    for rows in group_by_movie(candidates).values():
        total += int(math.ceil(len(rows) * unc_quantile))
    return total


def make_linear_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_ratio: float,
    total_steps: int,
):
    total_steps = max(1, total_steps)
    warmup_steps = int(total_steps * warmup_ratio)
    return get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps), warmup_steps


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


@torch.no_grad()
def score_candidates_with_model(
    model: torch.nn.Module,
    tokenizer: Any,
    candidates: list[dict[str, Any]],
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> list[dict[str, Any]]:
    needed = set()
    for row in candidates:
        needed.add((row["movie_id"], row["pos_tag_id"]))
        needed.add((row["movie_id"], row["neg_tag_id"]))
    scoring_items = [row for row in items if (row["movie_id"], row["tag_id"]) in needed]
    scores = score_items(model, tokenizer, scoring_items, device, batch_size, max_length)
    scored = []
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


def select_extreme_by_movie(candidates: list[dict[str, Any]], target_counts: dict[str, int]) -> list[dict[str, Any]]:
    candidates_by_movie = group_by_movie(candidates)
    selected = []
    for movie_id, count in sorted(target_counts.items()):
        pool = candidates_by_movie.get(movie_id, [])
        if len(pool) < count:
            raise ValueError(f"Movie {movie_id} has {len(pool)} extreme candidates, need {count}.")
        pool_sorted = sorted(pool, key=lambda row: (-int(row["tier_gap"]), pair_key(row)))
        selected.extend({**row, "aux_type": "ext"} for row in pool_sorted[:count])
    return selected


def make_loader(
    pairs: list[dict[str, Any]],
    item_text: dict[tuple[str, str], str],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        PairDataset(pairs, item_text),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=make_pair_collate(tokenizer, max_length),
    )


def learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def add_eval_row(
    history: list[dict[str, Any]],
    metrics: dict[str, Any],
    *,
    condition: str,
    phase_name: str,
    phase_index: int,
    phase_local_step: int,
    train_pairs_name: str | None,
    num_train_pairs: int | None,
    eval_pairs_name: str,
    global_step: int,
    event: str,
    intermediate: bool,
    train_loss: float | None,
    lr: float,
) -> None:
    row = dict(metrics)
    row.update(
        {
            "condition": condition,
            "phase": phase_name,
            "phase_index": phase_index,
            "phase_local_step": phase_local_step,
            "train_pairs": train_pairs_name,
            "num_train_pairs": num_train_pairs,
            "eval_pairs": eval_pairs_name,
            "global_step": global_step,
            "step": global_step,
            "event": event,
            "intermediate": intermediate,
            "train_loss": train_loss,
            "learning_rate": lr,
        }
    )
    history.append(row)
    print(json.dumps(row, indent=2), flush=True)


def train_phase(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    items: list[dict[str, Any]],
    eval_pairs: list[dict[str, Any]],
    intermediate_eval_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
    history: list[dict[str, Any]],
    condition: str,
    phase_name: str,
    phase_index: int,
    train_pairs_name: str,
    train_pairs: list[dict[str, Any]],
    item_text: dict[tuple[str, str], str],
    epochs: int,
    seed: int,
    global_step: int,
) -> int:
    loader = make_loader(train_pairs, item_text, tokenizer, args.max_length, args.batch_size, seed)
    phase_local_step = 0
    phase_losses: list[float] = []
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        progress = tqdm(loader, desc=f"{phase_name} epoch {epoch}")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            scores = model_scores(model, batch, device)
            loss = pairwise_loss(scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            global_step += 1
            phase_local_step += 1

            loss_value = float(loss.detach().cpu())
            epoch_losses.append(loss_value)
            phase_losses.append(loss_value)
            progress.set_postfix(loss=np.mean(epoch_losses[-50:]), lr=learning_rate(optimizer))

            if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                metrics = evaluate(
                    model,
                    tokenizer,
                    items,
                    intermediate_eval_pairs,
                    args,
                    device,
                    skip_ranking_metrics=args.intermediate_skip_ranking_metrics,
                )
                add_eval_row(
                    history,
                    metrics,
                    condition=condition,
                    phase_name=phase_name,
                    phase_index=phase_index,
                    phase_local_step=phase_local_step,
                    train_pairs_name=train_pairs_name,
                    num_train_pairs=len(train_pairs),
                    eval_pairs_name=args.eval_pairs,
                    global_step=global_step,
                    event="step",
                    intermediate=True,
                    train_loss=float(np.mean(epoch_losses[-50:])),
                    lr=learning_rate(optimizer),
                )
                model.train()

    metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
    add_eval_row(
        history,
        metrics,
        condition=condition,
        phase_name=phase_name,
        phase_index=phase_index,
        phase_local_step=phase_local_step,
        train_pairs_name=train_pairs_name,
        num_train_pairs=len(train_pairs),
        eval_pairs_name=args.eval_pairs,
        global_step=global_step,
        event="phase_end",
        intermediate=False,
        train_loss=float(np.mean(phase_losses)) if phase_losses else None,
        lr=learning_rate(optimizer),
    )
    return global_step


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    aux_dir = args.output_dir / "aux_pairs"
    aux_dir.mkdir(exist_ok=True)

    set_seed(args.seed)

    items = read_jsonl(args.data_dir / "items.jsonl")
    source_pairs = read_jsonl(args.data_dir / args.source_pairs)
    hasse_pairs = read_jsonl(args.data_dir / args.hasse_pairs)
    phase1_pairs = read_jsonl(args.data_dir / args.phase1_pairs)
    eval_pairs = read_jsonl(args.data_dir / args.eval_pairs)
    if args.max_eval_pairs and args.max_eval_pairs < len(eval_pairs):
        eval_pairs = random.Random(args.seed + 1).sample(eval_pairs, args.max_eval_pairs)
    intermediate_eval_pairs = eval_pairs
    if args.intermediate_max_eval_pairs and args.intermediate_max_eval_pairs < len(eval_pairs):
        intermediate_eval_pairs = random.Random(args.seed + 2).sample(eval_pairs, args.intermediate_max_eval_pairs)

    item_text = {(row["movie_id"], row["tag_id"]): row["text"] for row in items}
    model, tokenizer = load_model_and_tokenizer(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    estimated_aux_count = estimate_aux_count_by_unc_quantile(source_pairs, hasse_pairs, args.unc_quantile)
    estimated_phase2_pairs = len(hasse_pairs) + estimated_aux_count
    total_steps = math.ceil(len(phase1_pairs) / args.batch_size) * args.phase1_epochs
    total_steps += math.ceil(estimated_phase2_pairs / args.batch_size) * args.phase2_epochs
    scheduler, warmup_steps = make_linear_scheduler(optimizer, args.warmup_ratio, total_steps)

    history: list[dict[str, Any]] = []
    global_step = 0
    initial_metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
    add_eval_row(
        history,
        initial_metrics,
        condition=args.condition,
        phase_name="initial",
        phase_index=0,
        phase_local_step=0,
        train_pairs_name=None,
        num_train_pairs=None,
        eval_pairs_name=args.eval_pairs,
        global_step=global_step,
        event="initial",
        intermediate=False,
        train_loss=None,
        lr=learning_rate(optimizer),
    )

    global_step = train_phase(
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        scheduler=scheduler,
        items=items,
        eval_pairs=eval_pairs,
        intermediate_eval_pairs=intermediate_eval_pairs,
        args=args,
        device=device,
        history=history,
        condition=args.condition,
        phase_name="phase1_random",
        phase_index=1,
        train_pairs_name=args.phase1_pairs,
        train_pairs=phase1_pairs,
        item_text=item_text,
        epochs=args.phase1_epochs,
        seed=args.seed + 1000,
        global_step=global_step,
    )

    candidates = non_hasse_candidates(source_pairs, hasse_pairs)
    scored = score_candidates_with_model(
        model,
        tokenizer,
        candidates,
        items,
        device,
        args.score_batch_size,
        args.max_length,
    )
    mis_pairs, unc_pairs, rnd_pairs, aux_diagnostics = select_aux(scored, args.unc_quantile, args.seed)
    ext_pairs = select_extreme_by_movie(scored, count_by_movie(unc_pairs))
    hasse_counts = count_by_movie(hasse_pairs)
    aux_counts = count_by_movie(unc_pairs)
    hasse_aux_counts = {
        movie_id: hasse_counts.get(movie_id, 0) + aux_counts.get(movie_id, 0)
        for movie_id in sorted(set(hasse_counts) | set(aux_counts))
    }
    random_hasse_aux_budget, random_baseline_stats = sample_random_by_movie(
        source_pairs,
        hasse_aux_counts,
        random.Random(args.seed + 100000),
        "phase2_hasse_aux_budget",
        excluded_keys={pair_key(row) for row in phase1_pairs},
    )

    aux_by_condition = {
        "unc": unc_pairs,
        "mis": mis_pairs,
        "rnd": rnd_pairs,
        "ext": ext_pairs,
    }
    phase2_pairs_by_condition = {
        name: [*hasse_pairs, *aux_pairs] for name, aux_pairs in aux_by_condition.items()
    }
    phase2_pairs_by_condition["rnd_rnd"] = random_hasse_aux_budget
    phase2_train_pairs = phase2_pairs_by_condition[args.condition]
    phase2_train_name = (
        "pairs_random_hasse_aux_budget_train.jsonl"
        if args.condition == "rnd_rnd"
        else f"pairs_hasse_{args.condition}_train.jsonl"
    )

    write_jsonl(aux_dir / "pairs_scored_non_hasse_candidates.jsonl", scored)
    write_jsonl(aux_dir / "pairs_hasse_train.jsonl", hasse_pairs)
    write_jsonl(aux_dir / "pairs_random_hasse_aux_budget_train.jsonl", random_hasse_aux_budget)
    for name, aux_pairs in aux_by_condition.items():
        write_jsonl(aux_dir / f"pairs_aux_{name}.jsonl", aux_pairs)
        write_jsonl(aux_dir / f"pairs_hasse_{name}_train.jsonl", phase2_pairs_by_condition[name])

    aux_metadata = {
        "condition": args.condition,
        "data_dir": str(args.data_dir),
        "seed": args.seed,
        "unc_quantile": args.unc_quantile,
        "constant_learning_rate": False,
        "estimated_total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "num_items": len(items),
        "num_source_pairs": len(source_pairs),
        "num_hasse_pairs": len(hasse_pairs),
        "num_phase1_random_pairs": len(phase1_pairs),
        "num_candidates_non_hasse": len(candidates),
        "num_aux_mis": len(mis_pairs),
        "num_aux_unc": len(unc_pairs),
        "num_aux_rnd": len(rnd_pairs),
        "num_aux_ext": len(ext_pairs),
        "num_hasse_mis_pairs": len(phase2_pairs_by_condition["mis"]),
        "num_hasse_unc_pairs": len(phase2_pairs_by_condition["unc"]),
        "num_hasse_rnd_pairs": len(phase2_pairs_by_condition["rnd"]),
        "num_hasse_ext_pairs": len(phase2_pairs_by_condition["ext"]),
        "num_random_hasse_aux_budget_pairs": len(random_hasse_aux_budget),
        "random_hasse_aux_budget_count_match": count_by_movie(random_hasse_aux_budget) == hasse_aux_counts,
        "hasse_ext_count_match": count_by_movie(ext_pairs) == aux_counts,
        "phase1_random_random_hasse_aux_budget_overlap": len(
            {pair_key(row) for row in phase1_pairs} & {pair_key(row) for row in random_hasse_aux_budget}
        ),
        "mis_gap_counts": gap_counts(mis_pairs),
        "unc_gap_counts": gap_counts(unc_pairs),
        "rnd_gap_counts": gap_counts(rnd_pairs),
        "ext_gap_counts": gap_counts(ext_pairs),
        "random_hasse_aux_budget_gap_counts": gap_counts(random_hasse_aux_budget),
        **summarize([row["score_margin"] for row in scored], "candidate_score_margin"),
        **summarize([row["abs_score_margin"] for row in scored], "candidate_abs_score_margin"),
        **summarize([row["score_margin"] for row in mis_pairs], "mis_score_margin"),
        **summarize([row["abs_score_margin"] for row in unc_pairs], "unc_abs_score_margin"),
        **aux_diagnostics,
        **random_baseline_stats,
    }
    (aux_dir / "metadata_aux.json").write_text(
        json.dumps(aux_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    phase2_start_metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
    add_eval_row(
        history,
        phase2_start_metrics,
        condition=args.condition,
        phase_name="phase2",
        phase_index=2,
        phase_local_step=0,
        train_pairs_name=phase2_train_name,
        num_train_pairs=len(phase2_train_pairs),
        eval_pairs_name=args.eval_pairs,
        global_step=global_step,
        event="phase_start_before_training",
        intermediate=False,
        train_loss=None,
        lr=learning_rate(optimizer),
    )

    global_step = train_phase(
        model=model,
        tokenizer=tokenizer,
        optimizer=optimizer,
        scheduler=scheduler,
        items=items,
        eval_pairs=eval_pairs,
        intermediate_eval_pairs=intermediate_eval_pairs,
        args=args,
        device=device,
        history=history,
        condition=args.condition,
        phase_name="phase2",
        phase_index=2,
        train_pairs_name=phase2_train_name,
        train_pairs=phase2_train_pairs,
        item_text=item_text,
        epochs=args.phase2_epochs,
        seed=args.seed + 2000,
        global_step=global_step,
    )

    summary = {
        "condition": args.condition,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "model_name": args.model_name,
        "constant_learning_rate": False,
        "estimated_total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "phases": [
            {
                "index": 1,
                "name": "phase1_random",
                "pairs": args.phase1_pairs,
                "epochs": args.phase1_epochs,
                "num_pairs": len(phase1_pairs),
            },
            {
                "index": 2,
                "name": "phase2",
                "pairs": phase2_train_name,
                "epochs": args.phase2_epochs,
                "num_pairs": len(phase2_train_pairs),
            },
        ],
        "aux_metadata": aux_metadata,
        "metrics": history,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "aux_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
    )
    if args.save_model:
        model.save_pretrained(args.output_dir / "model")
        tokenizer.save_pretrained(args.output_dir / "model")


if __name__ == "__main__":
    main()
