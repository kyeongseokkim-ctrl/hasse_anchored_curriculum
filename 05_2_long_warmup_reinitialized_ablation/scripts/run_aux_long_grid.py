#!/usr/bin/env python3
"""Run the long auxiliary experiment grid."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_REPO = ROOT.parent
CONDITIONS = ("unc", "mis", "rnd", "ext", "rnd_rnd")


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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--eval-every-steps", type=int, default=0)
    parser.add_argument("--intermediate-max-eval-pairs", type=int, default=0)
    parser.add_argument("--intermediate-skip-ranking-metrics", action="store_true")
    parser.add_argument("--score-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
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


def completed_train_pairwise_run(path: Path) -> bool:
    return (path / "metrics.json").exists() and (path / "model").exists()


def completed_aux_pairs(path: Path) -> bool:
    required = [
        "metadata_aux.json",
        "pairs_hasse_unc_train.jsonl",
        "pairs_hasse_mis_train.jsonl",
        "pairs_hasse_rnd_train.jsonl",
        "pairs_hasse_ext_train.jsonl",
        "pairs_random_hasse_aux_budget_train.jsonl",
    ]
    return all((path / name).exists() for name in required)


def can_update_ext_only(path: Path) -> bool:
    required = [
        "metadata_aux.json",
        "pairs_hasse_train.jsonl",
        "pairs_aux_unc.jsonl",
        "pairs_scored_non_hasse_candidates.jsonl",
    ]
    return all((path / name).exists() for name in required)


def completed_condition_run(path: Path) -> bool:
    return (path / "aux_long_summary.json").exists() and (path / "phase3" / "metrics.json").exists()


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
    return ROOT / "datasets" / "aux_long_base" / f"seed_{seed}"


def warmstart_root(data_seed: int, train_seed: int) -> Path:
    return ROOT / "runs" / "warmstart" / "aux_long_base" / f"seed_{data_seed}" / f"train_seed_{train_seed}"


def warmstart_phase1_dir(data_seed: int, train_seed: int) -> Path:
    return warmstart_root(data_seed, train_seed) / "phase1_random"


def warmstart_phase2_dir(data_seed: int, train_seed: int) -> Path:
    return warmstart_root(data_seed, train_seed) / "phase2_random"


def aux_pairs_dir(data_seed: int, train_seed: int) -> Path:
    return ROOT / "aux_pairs" / "aux_long_base" / f"seed_{data_seed}" / f"train_seed_{train_seed}"


def condition_dir(condition: str, data_seed: int, train_seed: int) -> Path:
    return ROOT / "runs" / condition / "aux_long_base" / f"seed_{data_seed}" / f"train_seed_{train_seed}"


def add_train_flags(cmd: list[str], args: argparse.Namespace, train_seed: int) -> list[str]:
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
            "--seed",
            str(train_seed),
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
        cmd.append("--use-lora")
    return cmd


def prepare_data(args: argparse.Namespace) -> None:
    validate_ml25m_dir(args.ml25m_dir)
    build_dataset = EXPERIMENT_REPO / "common" / "build_dataset.py"
    build_aux_base = ROOT / "scripts" / "build_aux_long_base_dataset.py"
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
                "--phase1-random-seed",
                str(seed),
                "--phase2-random-seed",
                str(seed + 100000),
            ]
            if not args.overwrite:
                cmd.append("--no-overwrite")
            run(cmd)
        else:
            print(f"skip existing aux long base dataset: {aux_dir}", flush=True)


def train_warmstart(args: argparse.Namespace, data_seed: int, train_seed: int) -> None:
    train_pairwise = EXPERIMENT_REPO / "common" / "train_pairwise.py"
    phase1_dir = warmstart_phase1_dir(data_seed, train_seed)
    phase2_dir = warmstart_phase2_dir(data_seed, train_seed)

    if completed_train_pairwise_run(phase1_dir) and not args.overwrite:
        print(f"skip existing warmstart phase1: {phase1_dir}", flush=True)
    else:
        cmd = [
            sys.executable,
            str(train_pairwise),
            "--data-dir",
            str(aux_base_dir(data_seed)),
            "--train-pairs",
            "pairs_random_phase1_train.jsonl",
            "--output-dir",
            str(phase1_dir),
            "--model-name",
            args.model_name,
            "--epochs",
            "1",
        ]
        if not (args.overwrite or non_empty_dir(phase1_dir)):
            cmd.append("--no-overwrite")
        run(add_train_flags(cmd, args, train_seed))

    if completed_train_pairwise_run(phase2_dir) and not args.overwrite:
        print(f"skip existing warmstart phase2: {phase2_dir}", flush=True)
    else:
        cmd = [
            sys.executable,
            str(train_pairwise),
            "--data-dir",
            str(aux_base_dir(data_seed)),
            "--train-pairs",
            "pairs_random_phase2_train.jsonl",
            "--output-dir",
            str(phase2_dir),
            "--model-name",
            str(phase1_dir / "model"),
            "--epochs",
            "1",
        ]
        if not (args.overwrite or non_empty_dir(phase2_dir)):
            cmd.append("--no-overwrite")
        run(add_train_flags(cmd, args, train_seed))


def build_aux_pairs(args: argparse.Namespace, data_seed: int, train_seed: int) -> None:
    out_dir = aux_pairs_dir(data_seed, train_seed)
    if completed_aux_pairs(out_dir) and not args.overwrite:
        print(f"skip existing aux pairs: {out_dir}", flush=True)
        return
    if can_update_ext_only(out_dir) and not args.overwrite:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "build_aux_long_pairs.py"),
            "--data-dir",
            str(aux_base_dir(data_seed)),
            "--model-path",
            str(warmstart_phase2_dir(data_seed, train_seed) / "model"),
            "--output-dir",
            str(out_dir),
            "--seed",
            str(train_seed),
            "--ext-only",
        ]
        run(cmd)
        return
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "build_aux_long_pairs.py"),
        "--data-dir",
        str(aux_base_dir(data_seed)),
        "--model-path",
        str(warmstart_phase2_dir(data_seed, train_seed) / "model"),
        "--output-dir",
        str(aux_pairs_dir(data_seed, train_seed)),
        "--seed",
        str(train_seed),
        "--unc-quantile",
        str(args.unc_quantile),
        "--batch-size",
        str(args.score_batch_size),
    ]
    if args.local_files_only:
        cmd.append("--local-files-only")
    if not args.overwrite and not non_empty_dir(out_dir):
        cmd.append("--no-overwrite")
    run(cmd)


def train_conditions(args: argparse.Namespace, data_seed: int, train_seed: int) -> None:
    for condition in args.conditions:
        out_dir = condition_dir(condition, data_seed, train_seed)
        run_overwrite = args.overwrite
        if completed_condition_run(out_dir) and not args.overwrite:
            print(f"skip existing run: {out_dir}", flush=True)
            continue
        if non_empty_dir(out_dir) and not args.overwrite:
            print(f"rerun incomplete run: {out_dir}", flush=True)
            run_overwrite = True
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "train_aux_long.py"),
            "--aux-dir",
            str(aux_pairs_dir(data_seed, train_seed)),
            "--warmstart-model",
            str(warmstart_phase2_dir(data_seed, train_seed) / "model"),
            "--output-dir",
            str(out_dir),
            "--condition",
            condition,
            "--seed",
            str(train_seed),
            "--batch-size",
            str(args.batch_size),
            "--eval-batch-size",
            str(args.eval_batch_size),
            "--eval-every-steps",
            str(args.eval_every_steps),
            "--learning-rate",
            str(args.learning_rate),
        ]
        if args.local_files_only:
            cmd.append("--local-files-only")
        if args.intermediate_max_eval_pairs:
            cmd.extend(["--intermediate-max-eval-pairs", str(args.intermediate_max_eval_pairs)])
        if args.intermediate_skip_ranking_metrics:
            cmd.append("--intermediate-skip-ranking-metrics")
        if args.use_lora:
            cmd.append("--use-lora")
        if run_overwrite:
            cmd.append("--overwrite")
        run(cmd)


def train_grid(args: argparse.Namespace) -> None:
    if args.use_lora and importlib.util.find_spec("peft") is None:
        raise ImportError(
            "--use-lora requires peft in the current Python environment. "
            "Install Hasse_experiments/requirements-lora.txt, run with a Python that has peft, "
            "or remove --use-lora."
        )
    for data_seed in args.data_seeds:
        for train_seed in args.train_seeds:
            train_warmstart(args, data_seed, train_seed)
            build_aux_pairs(args, data_seed, train_seed)
            train_conditions(args, data_seed, train_seed)


def analyze() -> None:
    run(
        [
            sys.executable,
            str(ROOT / "scripts" / "analyze_aux_long.py"),
            "--runs-dir",
            str(ROOT / "runs"),
            "--aux-pairs-dir",
            str(ROOT / "aux_pairs"),
            "--output-dir",
            str(ROOT / "analysis_outputs"),
        ]
    )


def main() -> None:
    args = parse_args()
    for name in ("datasets", "runs", "aux_pairs", "analysis_outputs"):
        (ROOT / name).mkdir(exist_ok=True)
    if not args.train_only:
        prepare_data(args)
    if not args.prepare_only:
        train_grid(args)
    if args.analyze:
        analyze()


if __name__ == "__main__":
    main()
