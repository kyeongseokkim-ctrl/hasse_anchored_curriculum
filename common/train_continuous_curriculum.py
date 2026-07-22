#!/usr/bin/env python3
"""Train three-stage curriculum conditions without phase restarts."""

from __future__ import annotations

import argparse
import json
import random
import sys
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
    set_seed,
)


CONDITIONS = {
    "ext_rnd_hasse": [
        ("phase1_ext", "pairs_ext_phase1_train.jsonl"),
        ("phase2_random", "pairs_random_phase2_hasse_budget_train.jsonl"),
        ("phase3_hasse", "pairs_hasse_phase3_train.jsonl"),
    ],
    "rnd_rnd_hasse": [
        ("phase1_random", "pairs_random_phase1_ext_budget_train.jsonl"),
        ("phase2_random", "pairs_random_phase2_hasse_budget_train.jsonl"),
        ("phase3_hasse", "pairs_hasse_phase3_train.jsonl"),
    ],
    "ext_rnd_rnd": [
        ("phase1_ext", "pairs_ext_phase1_train.jsonl"),
        ("phase2_random", "pairs_random_phase2_hasse_budget_train.jsonl"),
        ("phase3_random", "pairs_random_phase3_hasse_budget_train.jsonl"),
    ],
    "rnd_rnd_rnd": [
        ("phase1_random", "pairs_random_phase1_ext_budget_train.jsonl"),
        ("phase2_random", "pairs_random_phase2_hasse_budget_train.jsonl"),
        ("phase3_random", "pairs_random_phase3_hasse_budget_train.jsonl"),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=sorted(CONDITIONS), required=True)
    parser.add_argument("--eval-pairs", type=str, default="pairs_test_heldout_movies_full.jsonl")
    parser.add_argument("--model-name", type=str, default="roberta-base")
    parser.add_argument("--epochs-per-phase", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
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


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    items = read_jsonl(args.data_dir / "items.jsonl")
    eval_pairs = read_jsonl(args.data_dir / args.eval_pairs)
    if args.max_eval_pairs and args.max_eval_pairs < len(eval_pairs):
        eval_pairs = random.Random(args.seed + 1).sample(eval_pairs, args.max_eval_pairs)
    intermediate_eval_pairs = eval_pairs
    if args.intermediate_max_eval_pairs and args.intermediate_max_eval_pairs < len(eval_pairs):
        intermediate_eval_pairs = random.Random(args.seed + 2).sample(eval_pairs, args.intermediate_max_eval_pairs)

    phases = []
    for phase_index, (phase_name, pair_file) in enumerate(CONDITIONS[args.condition], start=1):
        pairs = read_jsonl(args.data_dir / pair_file)
        phases.append(
            {
                "index": phase_index,
                "name": phase_name,
                "pairs_file": pair_file,
                "pairs": pairs,
                "epochs": args.epochs_per_phase,
            }
        )

    item_text = {(row["movie_id"], row["tag_id"]): row["text"] for row in items}
    model, tokenizer = load_model_and_tokenizer(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loaders = []
    for phase in phases:
        loaders.append(
            make_loader(
                phase["pairs"],
                item_text,
                tokenizer,
                args.max_length,
                args.batch_size,
                args.seed + phase["index"] * 1000,
            )
        )

    total_steps = sum(len(loader) * phase["epochs"] for loader, phase in zip(loaders, phases))
    total_steps = max(1, total_steps)
    warmup_steps = int(total_steps * args.warmup_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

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

    for phase, loader in zip(phases, loaders):
        phase_local_step = 0
        if phase["index"] > 1:
            metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
            add_eval_row(
                history,
                metrics,
                condition=args.condition,
                phase_name=phase["name"],
                phase_index=phase["index"],
                phase_local_step=0,
                train_pairs_name=phase["pairs_file"],
                num_train_pairs=len(phase["pairs"]),
                eval_pairs_name=args.eval_pairs,
                global_step=global_step,
                event="phase_start_before_training",
                intermediate=False,
                train_loss=None,
                lr=learning_rate(optimizer),
            )

        phase_losses: list[float] = []
        for epoch in range(1, phase["epochs"] + 1):
            model.train()
            epoch_losses: list[float] = []
            progress = tqdm(loader, desc=f"{phase['name']} epoch {epoch}")
            for batch in progress:
                optimizer.zero_grad(set_to_none=True)
                scores = model_scores(model, batch, device)
                loss = pairwise_loss(scores)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                global_step += 1
                phase_local_step += 1

                loss_value = float(loss.detach().cpu())
                epoch_losses.append(loss_value)
                phase_losses.append(loss_value)
                progress.set_postfix(loss=np.mean(epoch_losses[-50:]), lr=learning_rate(optimizer))

                if (
                    args.eval_every_steps > 0
                    and global_step % args.eval_every_steps == 0
                    and global_step < total_steps
                ):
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
                        condition=args.condition,
                        phase_name=phase["name"],
                        phase_index=phase["index"],
                        phase_local_step=phase_local_step,
                        train_pairs_name=phase["pairs_file"],
                        num_train_pairs=len(phase["pairs"]),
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
            condition=args.condition,
            phase_name=phase["name"],
            phase_index=phase["index"],
            phase_local_step=phase_local_step,
            train_pairs_name=phase["pairs_file"],
            num_train_pairs=len(phase["pairs"]),
            eval_pairs_name=args.eval_pairs,
            global_step=global_step,
            event="phase_end",
            intermediate=False,
            train_loss=float(np.mean(phase_losses)) if phase_losses else None,
            lr=learning_rate(optimizer),
        )

    summary = {
        "condition": args.condition,
        "data_dir": str(args.data_dir),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "model_name": args.model_name,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "continuous_optimizer": True,
        "continuous_scheduler": True,
        "constant_learning_rate": False,
        "phases": [
            {
                "index": phase["index"],
                "name": phase["name"],
                "pairs": phase["pairs_file"],
                "epochs": phase["epochs"],
                "num_pairs": len(phase["pairs"]),
            }
            for phase in phases
        ],
        "metrics": history,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "curriculum_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
    )
    if args.save_model:
        model.save_pretrained(args.output_dir / "model")
        tokenizer.save_pretrained(args.output_dir / "model")


if __name__ == "__main__":
    main()
