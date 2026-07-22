#!/usr/bin/env python3
"""Train long warm-start Hasse+Aux conditions from one shared Rnd->Rnd state."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_pairwise import evaluate, load_model_and_tokenizer, read_jsonl, set_seed  # noqa: E402
from train_continuous_aux import (  # noqa: E402
    CONDITIONS,
    add_eval_row,
    count_by_movie,
    estimate_aux_count_by_unc_quantile,
    gap_counts,
    learning_rate,
    make_linear_scheduler,
    non_hasse_candidates,
    pair_key,
    sample_random_by_movie,
    score_candidates_with_model,
    select_aux,
    select_extreme_by_movie,
    summarize,
    train_phase,
    write_jsonl,
)


def parse_condition_list(value: str) -> list[str]:
    conditions = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown conditions: {', '.join(unknown)}")
    return conditions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conditions", type=parse_condition_list, default=list(CONDITIONS))
    parser.add_argument("--source-pairs", type=str, default="pairs_eval_full.jsonl")
    parser.add_argument("--hasse-pairs", type=str, default="pairs_hasse_train.jsonl")
    parser.add_argument("--phase1-pairs", type=str, default="pairs_random_phase1_train.jsonl")
    parser.add_argument("--phase2-pairs", type=str, default="pairs_random_phase2_train.jsonl")
    parser.add_argument("--phase1-name", type=str, default="phase1_random")
    parser.add_argument("--phase2-name", type=str, default="phase2_random")
    parser.add_argument("--phase3-name", type=str, default="phase3")
    parser.add_argument("--eval-pairs", type=str, default="pairs_test_heldout_movies_full.jsonl")
    parser.add_argument("--model-name", type=str, default="roberta-base")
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


def clone_model_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def relabel_history(history: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    rows = copy.deepcopy(history)
    for row in rows:
        row["condition"] = condition
    return rows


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
    phase2_pairs = read_jsonl(args.data_dir / args.phase2_pairs)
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
    estimated_phase3_pairs = len(hasse_pairs) + estimated_aux_count
    phase1_steps = (len(phase1_pairs) + args.batch_size - 1) // args.batch_size
    phase2_steps = (len(phase2_pairs) + args.batch_size - 1) // args.batch_size
    phase3_steps = (estimated_phase3_pairs + args.batch_size - 1) // args.batch_size
    total_steps = phase1_steps + phase2_steps + phase3_steps
    scheduler, warmup_steps = make_linear_scheduler(optimizer, args.warmup_ratio, total_steps)

    warm_history: list[dict[str, Any]] = []
    global_step = 0
    initial_metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
    add_eval_row(
        warm_history,
        initial_metrics,
        condition="shared",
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
        history=warm_history,
        condition="shared",
        phase_name=args.phase1_name,
        phase_index=1,
        train_pairs_name=args.phase1_pairs,
        train_pairs=phase1_pairs,
        item_text=item_text,
        epochs=1,
        seed=args.seed + 1000,
        global_step=global_step,
    )
    phase2_start = evaluate(model, tokenizer, items, eval_pairs, args, device)
    add_eval_row(
        warm_history,
        phase2_start,
        condition="shared",
        phase_name=args.phase2_name,
        phase_index=2,
        phase_local_step=0,
        train_pairs_name=args.phase2_pairs,
        num_train_pairs=len(phase2_pairs),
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
        history=warm_history,
        condition="shared",
        phase_name=args.phase2_name,
        phase_index=2,
        train_pairs_name=args.phase2_pairs,
        train_pairs=phase2_pairs,
        item_text=item_text,
        epochs=1,
        seed=args.seed + 2000,
        global_step=global_step,
    )

    warm_model_state = clone_model_state(model)
    warm_optimizer_state = copy.deepcopy(optimizer.state_dict())
    warm_scheduler_state = copy.deepcopy(scheduler.state_dict())
    warm_global_step = global_step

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
    warm_keys = {pair_key(row) for row in phase1_pairs} | {pair_key(row) for row in phase2_pairs}
    random_hasse_aux_budget, random_baseline_stats = sample_random_by_movie(
        source_pairs,
        hasse_aux_counts,
        random.Random(args.seed + 200000),
        "phase3_hasse_aux_budget",
        excluded_keys=warm_keys,
    )

    aux_by_condition = {"unc": unc_pairs, "mis": mis_pairs, "rnd": rnd_pairs, "ext": ext_pairs}
    phase3_pairs_by_condition = {name: [*hasse_pairs, *aux_pairs] for name, aux_pairs in aux_by_condition.items()}
    phase3_pairs_by_condition["rnd_rnd"] = random_hasse_aux_budget

    write_jsonl(aux_dir / "pairs_scored_non_hasse_candidates.jsonl", scored)
    write_jsonl(aux_dir / "pairs_hasse_train.jsonl", hasse_pairs)
    write_jsonl(aux_dir / "pairs_random_hasse_aux_budget_train.jsonl", random_hasse_aux_budget)
    for name, aux_pairs in aux_by_condition.items():
        write_jsonl(aux_dir / f"pairs_aux_{name}.jsonl", aux_pairs)
        write_jsonl(aux_dir / f"pairs_hasse_{name}_train.jsonl", phase3_pairs_by_condition[name])

    aux_metadata = {
        "conditions": args.conditions,
        "data_dir": str(args.data_dir),
        "seed": args.seed,
        "unc_quantile": args.unc_quantile,
        "constant_learning_rate": False,
        "estimated_total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "num_items": len(items),
        "num_source_pairs": len(source_pairs),
        "num_hasse_pairs": len(hasse_pairs),
        "num_phase1_pairs": len(phase1_pairs),
        "num_phase2_pairs": len(phase2_pairs),
        "num_phase1_random_pairs": len(phase1_pairs),
        "num_phase2_random_pairs": len(phase2_pairs),
        "num_candidates_non_hasse": len(candidates),
        "num_aux_mis": len(mis_pairs),
        "num_aux_unc": len(unc_pairs),
        "num_aux_rnd": len(rnd_pairs),
        "num_aux_ext": len(ext_pairs),
        "num_hasse_mis_pairs": len(phase3_pairs_by_condition["mis"]),
        "num_hasse_unc_pairs": len(phase3_pairs_by_condition["unc"]),
        "num_hasse_rnd_pairs": len(phase3_pairs_by_condition["rnd"]),
        "num_hasse_ext_pairs": len(phase3_pairs_by_condition["ext"]),
        "num_random_hasse_aux_budget_pairs": len(random_hasse_aux_budget),
        "random_hasse_aux_budget_count_match": count_by_movie(random_hasse_aux_budget) == hasse_aux_counts,
        "hasse_ext_count_match": count_by_movie(ext_pairs) == aux_counts,
        "warm_random_random_hasse_aux_budget_overlap": len(
            warm_keys & {pair_key(row) for row in random_hasse_aux_budget}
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
    (aux_dir / "metadata_aux_long.json").write_text(
        json.dumps(aux_metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for condition in args.conditions:
        condition_dir = args.output_dir / condition
        condition_dir.mkdir(exist_ok=True)
        model.load_state_dict(warm_model_state)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        optimizer.load_state_dict(warm_optimizer_state)
        scheduler, _ = make_linear_scheduler(optimizer, args.warmup_ratio, total_steps)
        scheduler.load_state_dict(warm_scheduler_state)
        global_step = warm_global_step
        history = relabel_history(warm_history, condition)

        phase3_pairs = phase3_pairs_by_condition[condition]
        phase3_train_name = (
            "pairs_random_hasse_aux_budget_train.jsonl"
            if condition == "rnd_rnd"
            else f"pairs_hasse_{condition}_train.jsonl"
        )
        phase3_start = evaluate(model, tokenizer, items, eval_pairs, args, device)
        add_eval_row(
            history,
            phase3_start,
            condition=condition,
            phase_name=args.phase3_name,
            phase_index=3,
            phase_local_step=0,
            train_pairs_name=phase3_train_name,
            num_train_pairs=len(phase3_pairs),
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
            condition=condition,
            phase_name=args.phase3_name,
            phase_index=3,
            train_pairs_name=phase3_train_name,
            train_pairs=phase3_pairs,
            item_text=item_text,
            epochs=1,
            seed=args.seed + 3000,
            global_step=global_step,
        )
        summary = {
            "condition": condition,
            "data_dir": str(args.data_dir),
            "output_dir": str(condition_dir),
            "seed": args.seed,
            "model_name": args.model_name,
            "constant_learning_rate": False,
            "estimated_total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "phases": [
                {"index": 1, "name": args.phase1_name, "pairs": args.phase1_pairs, "epochs": 1, "num_pairs": len(phase1_pairs)},
                {"index": 2, "name": args.phase2_name, "pairs": args.phase2_pairs, "epochs": 1, "num_pairs": len(phase2_pairs)},
                {"index": 3, "name": args.phase3_name, "pairs": phase3_train_name, "epochs": 1, "num_pairs": len(phase3_pairs)},
            ],
            "aux_metadata": aux_metadata,
            "metrics": history,
        }
        (condition_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        (condition_dir / "aux_long_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        if args.save_model:
            model.save_pretrained(condition_dir / "model")
            tokenizer.save_pretrained(condition_dir / "model")

    (args.output_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
