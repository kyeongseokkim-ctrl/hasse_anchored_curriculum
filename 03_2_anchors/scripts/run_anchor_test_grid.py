#!/usr/bin/env python3
"""Run the Hasse-anchor control grid."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_REPO = ROOT.parent
CONDITIONS = (
    "nonhasse_rnd_unc",
    "nonhasse_rnd_mis",
    "nonhasse_rnd_rnd",
    "nonhasse_rnd_ext",
    "nonhasse_smallgap_unc",
    "nonhasse_smallgap_mis",
    "nonhasse_smallgap_rnd",
    "nonhasse_smallgap_ext",
    "rnd_unc",
    "rnd_mis",
    "rnd_rnd",
    "rnd_ext",
    "smallgap_unc",
    "smallgap_mis",
    "smallgap_rnd",
    "smallgap_ext",
)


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
    parser.add_argument("--unc-quantile", type=float, default=0.25)
    parser.add_argument("--small-gap-min", type=int, default=1)
    parser.add_argument("--small-gap-max", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--score-batch-size", type=int, default=64)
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


def missing_seed_conditions(path: Path, conditions: list[str]) -> list[str]:
    return [
        condition
        for condition in conditions
        if not (path / condition / "anchor_test_summary.json").exists()
    ]


def validate_ml25m_dir(path: Path) -> None:
    required = ["movies.csv", "genome-tags.csv", "genome-scores.csv"]
    missing = [name for name in required if not (path / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing MovieLens files under {path}: {', '.join(missing)}. "
            "Pass --ml25m-dir /path/to/ml-25m or place the files under data/ml-25m/."
        )


def base_dataset_dir(seed: int) -> Path:
    return ROOT / "datasets" / "base" / f"seed_{seed}"


def aux_base_dir(seed: int) -> Path:
    return ROOT / "datasets" / "curriculum_aux_base" / f"seed_{seed}"


def run_dir(data_seed: int, train_seed: int) -> Path:
    return ROOT / "runs" / "curriculum_aux_base" / f"seed_{data_seed}" / f"train_seed_{train_seed}"


def prepare_data(args: argparse.Namespace) -> None:
    validate_ml25m_dir(args.ml25m_dir)
    build_dataset = EXPERIMENT_REPO / "common" / "build_dataset.py"
    build_aux_base = EXPERIMENT_REPO / "02_base_curriculum_ordering" / "scripts" / "build_curriculum_dataset.py"
    for seed in args.data_seeds:
        base_dir = base_dataset_dir(seed)
        aux_dir = aux_base_dir(seed)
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

        if args.overwrite or not non_empty_dir(aux_dir):
            cmd = [
                sys.executable,
                str(build_aux_base),
                "--base-data-dir",
                str(base_dir),
                "--output-dir",
                str(aux_dir),
                "--seed",
                str(seed),
            ]
            if not args.overwrite:
                cmd.append("--no-overwrite")
            run(cmd)
        else:
            print(f"skip existing curriculum aux base dataset: {aux_dir}", flush=True)


def train_grid(args: argparse.Namespace) -> None:
    if args.use_lora and importlib.util.find_spec("peft") is None:
        raise ImportError(
            "--use-lora requires peft in the current Python environment. "
            "Install peft, run with a Python that has peft, or remove --use-lora."
        )

    trainer = ROOT / "scripts" / "train_anchor_backbone_conditions.py"
    for data_seed in args.data_seeds:
        for train_seed in args.train_seeds:
            out_dir = run_dir(data_seed, train_seed)
            if args.overwrite:
                run_conditions = args.conditions
            else:
                run_conditions = missing_seed_conditions(out_dir, args.conditions)
            if not run_conditions:
                print(f"skip existing run: {out_dir}", flush=True)
                continue
            conditions = ",".join(run_conditions)
            cmd = [
                sys.executable,
                str(trainer),
                "--data-dir",
                str(aux_base_dir(data_seed)),
                "--output-dir",
                str(out_dir),
                "--conditions",
                conditions,
                "--hasse-pairs",
                "pairs_hasse_phase3_train.jsonl",
                "--phase1-pairs",
                "pairs_ext_phase1_train.jsonl",
                "--phase2-pairs",
                "pairs_random_phase2_hasse_budget_train.jsonl",
                "--phase1-name",
                "phase1_ext",
                "--phase2-name",
                "phase2_random",
                "--phase3-name",
                "phase3",
                "--model-name",
                args.model_name,
                "--seed",
                str(train_seed),
                "--unc-quantile",
                str(args.unc_quantile),
                "--small-gap-min",
                str(args.small_gap_min),
                "--small-gap-max",
                str(args.small_gap_max),
                "--batch-size",
                str(args.batch_size),
                "--eval-batch-size",
                str(args.eval_batch_size),
                "--score-batch-size",
                str(args.score_batch_size),
                "--eval-every-steps",
                str(args.eval_every_steps),
                "--learning-rate",
                str(args.learning_rate),
                "--weight-decay",
                str(args.weight_decay),
                "--warmup-ratio",
                str(args.warmup_ratio),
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
            if args.overwrite:
                cmd.append("--overwrite")
            run(cmd)


def analyze() -> None:
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_anchor_test.py"),
            "--runs-dir",
            str(ROOT / "runs"),
            "--hasse-runs-dir",
            str(EXPERIMENT_REPO / "04_full_curriculum_with_hasse_aux" / "runs"),
            "--hasse-analysis-dir",
            str(EXPERIMENT_REPO / "04_full_curriculum_with_hasse_aux" / "analysis_outputs"),
            "--output-dir",
            str(ROOT / "analysis_outputs"),
        ]
    )


def main() -> None:
    args = parse_args()
    for name in ("datasets", "runs", "analysis_outputs"):
        (ROOT / name).mkdir(exist_ok=True)
    if not args.train_only:
        prepare_data(args)
    if not args.prepare_only:
        train_grid(args)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
