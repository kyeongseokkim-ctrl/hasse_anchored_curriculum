#!/usr/bin/env python3
"""Run the no-curriculum Hasse diagnostic grid."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_REPO = ROOT.parent
CONDITIONS = ("rnd", "hasse")
PAIR_FILES = {
    "rnd": "pairs_random_hasse_budget_train.jsonl",
    "hasse": "pairs_hasse_train.jsonl",
}


def parse_seed_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_condition_list(value: str) -> list[str]:
    conditions = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(conditions) - set(CONDITIONS))
    if unknown:
        raise argparse.ArgumentTypeError(f"Unknown conditions: {', '.join(unknown)}")
    return conditions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ml25m-dir", type=Path, default=EXPERIMENT_REPO / "data" / "ml-25m")
    parser.add_argument("--data-seeds", type=parse_seed_list, default=parse_seed_list("41,42,43,44"))
    parser.add_argument("--train-seeds", type=parse_seed_list, default=parse_seed_list("41,42,43,44"))
    parser.add_argument("--conditions", type=parse_condition_list, default=list(CONDITIONS))
    parser.add_argument("--model-name", type=str, default="roberta-base")
    parser.add_argument("--num-train-movies", type=int, default=50)
    parser.add_argument("--num-test-movies", type=int, default=20)
    parser.add_argument("--tags-per-movie", type=int, default=100)
    parser.add_argument("--num-tiers", type=int, default=10)
    parser.add_argument("--tiering", choices=["global_quantile", "rank"], default="global_quantile")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--intermediate-max-eval-pairs", type=int, default=0)
    parser.add_argument("--intermediate-skip-ranking-metrics", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def run(cmd: list[str]) -> None:
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def non_empty_dir(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def completed_run(path: Path) -> bool:
    return (path / "metrics.json").exists() and (path / "args.json").exists()


def validate_ml25m_dir(path: Path) -> None:
    required = ["movies.csv", "genome-tags.csv", "genome-scores.csv"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing MovieLens files under {path}: {', '.join(missing)}. "
            "Pass --ml25m-dir /path/to/ml-25m or place the files under data/ml-25m/."
        )


def dataset_dir(seed: int) -> Path:
    return ROOT / "datasets" / "no_curriculum" / f"seed_{seed}"


def base_dataset_dir(seed: int) -> Path:
    return ROOT / "datasets" / "base" / f"seed_{seed}"


def run_dir(condition: str, data_seed: int, train_seed: int) -> Path:
    return ROOT / "runs" / condition / "no_curriculum" / f"seed_{data_seed}" / f"train_seed_{train_seed}"


def prepare_data(args: argparse.Namespace) -> None:
    validate_ml25m_dir(args.ml25m_dir)
    build_dataset = EXPERIMENT_REPO / "common" / "build_dataset.py"
    build_no_curriculum = ROOT / "scripts" / "build_no_curriculum_dataset.py"
    for seed in args.data_seeds:
        base_dir = base_dataset_dir(seed)
        no_curriculum_dir = dataset_dir(seed)
        if args.overwrite or not non_empty_dir(base_dir):
            cmd = [
                sys.executable,
                str(build_dataset),
                "--ml25m-dir",
                str(args.ml25m_dir),
                "--output-dir",
                str(ROOT / "datasets"),
                "--run-name",
                "base",
                "--num-train-movies",
                str(args.num_train_movies),
                "--num-test-movies",
                str(args.num_test_movies),
                "--tags-per-movie",
                str(args.tags_per_movie),
                "--num-tiers",
                str(args.num_tiers),
                "--tiering",
                args.tiering,
                "--seed",
                str(seed),
                "--random-pair-seed",
                str(seed),
            ]
            if not args.overwrite:
                cmd.append("--no-overwrite")
            run(cmd)
        else:
            print(f"skip existing base dataset: {base_dir}", flush=True)

        if args.overwrite or not non_empty_dir(no_curriculum_dir):
            cmd = [
                sys.executable,
                str(build_no_curriculum),
                "--base-data-dir",
                str(base_dir),
                "--output-dir",
                str(no_curriculum_dir),
                "--seed",
                str(seed),
                "--random-seed",
                str(seed),
            ]
            if not args.overwrite:
                cmd.append("--no-overwrite")
            run(cmd)
        else:
            print(f"skip existing no-curriculum dataset: {no_curriculum_dir}", flush=True)


def train_grid(args: argparse.Namespace) -> None:
    if args.use_lora and importlib.util.find_spec("peft") is None:
        raise ImportError(
            "--use-lora requires peft in the current Python environment. "
            "Install peft, run with a Python that has peft, or remove --use-lora."
        )

    trainer = EXPERIMENT_REPO / "common" / "train_pairwise.py"
    for data_seed in args.data_seeds:
        for train_seed in args.train_seeds:
            for condition in args.conditions:
                output_dir = run_dir(condition, data_seed, train_seed)
                if completed_run(output_dir) and not args.overwrite:
                    print(f"skip existing run: {output_dir}", flush=True)
                    continue
                cmd = [
                    sys.executable,
                    str(trainer),
                    "--data-dir",
                    str(dataset_dir(data_seed)),
                    "--train-pairs",
                    PAIR_FILES[condition],
                    "--eval-pairs",
                    "pairs_test_heldout_movies_full.jsonl",
                    "--output-dir",
                    str(output_dir),
                    "--model-name",
                    args.model_name,
                    "--epochs",
                    str(args.epochs),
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
                    "--seed",
                    str(train_seed),
                    "--save-model",
                ]
                if args.local_files_only:
                    cmd.append("--local-files-only")
                if args.intermediate_max_eval_pairs:
                    cmd.extend(["--intermediate-max-eval-pairs", str(args.intermediate_max_eval_pairs)])
                if args.intermediate_skip_ranking_metrics:
                    cmd.append("--intermediate-skip-ranking-metrics")
                if args.use_lora:
                    cmd.append("--use-lora")
                run(cmd)


def analyze() -> None:
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_no_curriculum.py"),
            "--runs-dir",
            str(ROOT / "runs"),
            "--output-dir",
            str(ROOT / "analysis_outputs"),
        ]
    )


def main() -> None:
    args = parse_args()
    (ROOT / "datasets").mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "analysis_outputs").mkdir(exist_ok=True)
    if not args.train_only:
        prepare_data(args)
    if not args.prepare_only:
        train_grid(args)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
