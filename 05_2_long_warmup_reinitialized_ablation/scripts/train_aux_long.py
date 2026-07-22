#!/usr/bin/env python3
"""Run the final auxiliary stage after a two-random-epoch warm start."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aux-dir", type=Path, required=True)
    parser.add_argument("--warmstart-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=["unc", "mis", "rnd", "rnd_rnd", "ext"], required=True)
    parser.add_argument(
        "--train-pairwise-script",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "common" / "train_pairwise.py",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--intermediate-max-eval-pairs", type=int, default=0)
    parser.add_argument("--intermediate-skip-ranking-metrics", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="query,value")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run_command(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def add_common_args(cmd: list[str], args: argparse.Namespace) -> list[str]:
    cmd.extend(
        [
            "--eval-pairs",
            "pairs_test_heldout_movies_full.jsonl",
            "--batch-size",
            str(args.batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--eval-every-steps",
            str(args.eval_every_steps),
            "--learning-rate",
            str(args.learning_rate),
            "--weight-decay",
            str(args.weight_decay),
            "--warmup-ratio",
            str(args.warmup_ratio),
            "--max-length",
            str(args.max_length),
            "--seed",
            str(args.seed),
            "--save-model",
        ]
    )
    if args.local_files_only:
        cmd.append("--local-files-only")
    if args.intermediate_max_eval_pairs:
        cmd.extend(["--intermediate-max-eval-pairs", str(args.intermediate_max_eval_pairs)])
    if args.intermediate_skip_ranking_metrics:
        cmd.append("--intermediate-skip-ranking-metrics")
    if args.use_lora:
        cmd.extend(
            [
                "--use-lora",
                "--lora-r",
                str(args.lora_r),
                "--lora-alpha",
                str(args.lora_alpha),
                "--lora-dropout",
                str(args.lora_dropout),
                "--lora-target-modules",
                args.lora_target_modules,
            ]
        )
    return cmd


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_pairs = (
        "pairs_random_hasse_aux_budget_train.jsonl"
        if args.condition == "rnd_rnd"
        else f"pairs_hasse_{args.condition}_train.jsonl"
    )
    phase3_dir = args.output_dir / "phase3"
    cmd = [
        sys.executable,
        str(args.train_pairwise_script),
        "--data-dir",
        str(args.aux_dir),
        "--train-pairs",
        train_pairs,
        "--output-dir",
        str(phase3_dir),
        "--model-name",
        str(args.warmstart_model),
        "--epochs",
        str(args.epochs),
    ]
    run_command(add_common_args(cmd, args))

    summary = {
        "condition": args.condition,
        "aux_dir": str(args.aux_dir),
        "warmstart_model": str(args.warmstart_model),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "phase3": {
            "pairs": train_pairs,
            "epochs": args.epochs,
            "output_dir": str(phase3_dir),
            "metrics": read_json(phase3_dir / "metrics.json"),
        },
    }
    (args.output_dir / "aux_long_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
