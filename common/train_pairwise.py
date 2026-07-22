#!/usr/bin/env python3
"""Train a scalar text reward model with pairwise preference loss."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, spearmanr
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

os.environ.setdefault("USE_TF", "0")

from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--train-pairs", type=str, required=True)
    parser.add_argument("--eval-pairs", type=str, default="pairs_eval_full.jsonl")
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
    parser.add_argument("--model-name", type=str, default="roberta-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-pairs", type=int, default=0)
    parser.add_argument("--max-eval-pairs", type=int, default=0)
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="If positive, run intermediate evaluation every N optimizer steps.",
    )
    parser.add_argument(
        "--intermediate-max-eval-pairs",
        type=int,
        default=0,
        help="Optional eval-pair subsample used only for intermediate step evaluations.",
    )
    parser.add_argument(
        "--intermediate-skip-ranking-metrics",
        action="store_true",
        help="Skip Spearman/Kendall/NDCG during intermediate step evaluations only.",
    )
    parser.add_argument("--skip-initial-eval", action="store_true")
    parser.add_argument("--skip-ranking-metrics", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-target-modules", type=str, default="query,value")
    parser.add_argument("--save-model", action="store_true")
    return parser.parse_args()


def resolve_output_dir(args: argparse.Namespace) -> None:
    args.output_root = str(args.output_dir)
    if args.run_name:
        args.output_dir = args.output_dir / args.run_name / f"seed_{args.seed}"
    if args.no_overwrite and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory already exists and is not empty: {args.output_dir}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):
    def __init__(self, pairs: list[dict[str, Any]], item_text: dict[tuple[str, str], str]):
        self.pairs = pairs
        self.item_text = item_text

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.pairs[idx]
        movie_id = row["movie_id"]
        return {
            "pos_text": self.item_text[(movie_id, row["pos_tag_id"])],
            "neg_text": self.item_text[(movie_id, row["neg_tag_id"])],
        }


def make_pair_collate(tokenizer: Any, max_length: int):
    def collate(batch: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        texts = []
        for row in batch:
            texts.append(row["pos_text"])
            texts.append(row["neg_text"])
        encoded = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return encoded

    return collate


def model_scores(model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    batch = {k: v.to(device) for k, v in batch.items()}
    return model(**batch).logits.squeeze(-1)


def pairwise_loss(scores: torch.Tensor) -> torch.Tensor:
    pos = scores[0::2]
    neg = scores[1::2]
    return F.softplus(-(pos - neg)).mean()


def maybe_apply_lora(model: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    if not args.use_lora:
        return model
    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise ImportError(
            "peft is not installed. Install peft or remove --use-lora."
        ) from exc

    target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def load_model_and_tokenizer(args: argparse.Namespace):
    adapter_config = Path(args.model_name) / "adapter_config.json"
    if adapter_config.exists():
        try:
            from peft import PeftConfig, PeftModel
        except ImportError as exc:
            raise ImportError("peft is required to load a LoRA checkpoint.") from exc

        peft_config = PeftConfig.from_pretrained(args.model_name)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
        base_model = AutoModelForSequenceClassification.from_pretrained(
            peft_config.base_model_name_or_path,
            num_labels=1,
            problem_type="regression",
            local_files_only=args.local_files_only,
        )
        model = PeftModel.from_pretrained(
            base_model,
            args.model_name,
            is_trainable=True,
            local_files_only=args.local_files_only,
        )
        model.print_trainable_parameters()
        return model, tokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=args.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
        problem_type="regression",
        local_files_only=args.local_files_only,
    )
    model = maybe_apply_lora(model, args)
    return model, tokenizer


@torch.no_grad()
def score_items(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> dict[tuple[str, str], float]:
    model.eval()
    scores: dict[tuple[str, str], float] = {}
    for start in tqdm(range(0, len(items), batch_size), desc="score_items"):
        chunk = items[start : start + batch_size]
        encoded = tokenizer(
            [row["text"] for row in chunk],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model_scores(model, encoded, device).detach().cpu().numpy()
        for row, score in zip(chunk, logits):
            scores[(row["movie_id"], row["tag_id"])] = float(score)
    return scores


def pair_accuracy_by_gap(
    pairs: list[dict[str, Any]], scores: dict[tuple[str, str], float]
) -> dict[str, Any]:
    total_correct = 0
    by_gap: dict[int, list[int]] = defaultdict(list)
    for row in pairs:
        pos_score = scores[(row["movie_id"], row["pos_tag_id"])]
        neg_score = scores[(row["movie_id"], row["neg_tag_id"])]
        correct = int(pos_score > neg_score)
        total_correct += correct
        by_gap[int(row["tier_gap"])].append(correct)

    metrics: dict[str, Any] = {"pair_acc_full": total_correct / len(pairs)}
    for gap, values in sorted(by_gap.items()):
        metrics[f"pair_acc_gap_{gap}"] = float(np.mean(values))
        metrics[f"num_pairs_gap_{gap}"] = len(values)
    return metrics


def dcg(relevances: list[float]) -> float:
    return sum((2.0**rel - 1.0) / math.log2(i + 2.0) for i, rel in enumerate(relevances))


def ranking_metrics(
    items: list[dict[str, Any]], scores: dict[tuple[str, str], float], ks: tuple[int, ...] = (10, 20)
) -> dict[str, Any]:
    by_movie: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in items:
        by_movie[row["movie_id"]].append(row)

    spearman_vals: list[float] = []
    kendall_vals: list[float] = []
    ndcg_values: dict[int, list[float]] = {k: [] for k in ks}

    for movie_items in by_movie.values():
        y_true = np.array([float(row["relevance"]) for row in movie_items])
        y_pred = np.array([scores[(row["movie_id"], row["tag_id"])] for row in movie_items])

        spearman = spearmanr(y_true, y_pred).correlation
        kendall = kendalltau(y_true, y_pred).correlation
        if not np.isnan(spearman):
            spearman_vals.append(float(spearman))
        if not np.isnan(kendall):
            kendall_vals.append(float(kendall))

        order = np.argsort(-y_pred)
        ideal = np.argsort(-y_true)
        for k in ks:
            kk = min(k, len(movie_items))
            actual_dcg = dcg([float(y_true[i]) for i in order[:kk]])
            ideal_dcg = dcg([float(y_true[i]) for i in ideal[:kk]])
            ndcg_values[k].append(actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0)

    metrics: dict[str, Any] = {
        "spearman_mean": float(np.mean(spearman_vals)),
        "kendall_mean": float(np.mean(kendall_vals)),
    }
    for k, values in ndcg_values.items():
        metrics[f"ndcg_at_{k}"] = float(np.mean(values))
    return metrics


def evaluate(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[dict[str, Any]],
    eval_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
    device: torch.device,
    skip_ranking_metrics: bool | None = None,
) -> dict[str, Any]:
    skip_ranking = args.skip_ranking_metrics if skip_ranking_metrics is None else skip_ranking_metrics
    eval_movie_ids = {row["movie_id"] for row in eval_pairs}
    if skip_ranking:
        needed = set()
        for row in eval_pairs:
            needed.add((row["movie_id"], row["pos_tag_id"]))
            needed.add((row["movie_id"], row["neg_tag_id"]))
        scoring_items = [row for row in items if (row["movie_id"], row["tag_id"]) in needed]
    else:
        scoring_items = [row for row in items if row["movie_id"] in eval_movie_ids]

    scores = score_items(
        model,
        tokenizer,
        scoring_items,
        device,
        args.eval_batch_size,
        args.max_length,
    )
    metrics = {}
    metrics.update(pair_accuracy_by_gap(eval_pairs, scores))
    if not skip_ranking:
        metrics.update(ranking_metrics(scoring_items, scores))
    return metrics


def main() -> None:
    args = parse_args()
    resolve_output_dir(args)
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = read_jsonl(args.data_dir / "items.jsonl")
    train_pairs = read_jsonl(args.data_dir / args.train_pairs)
    eval_pairs = read_jsonl(args.data_dir / args.eval_pairs)
    if args.max_train_pairs and args.max_train_pairs < len(train_pairs):
        rng = random.Random(args.seed)
        train_pairs = rng.sample(train_pairs, args.max_train_pairs)
    if args.max_eval_pairs and args.max_eval_pairs < len(eval_pairs):
        rng = random.Random(args.seed + 1)
        eval_pairs = rng.sample(eval_pairs, args.max_eval_pairs)
    intermediate_eval_pairs = eval_pairs
    if args.intermediate_max_eval_pairs and args.intermediate_max_eval_pairs < len(eval_pairs):
        rng = random.Random(args.seed + 2)
        intermediate_eval_pairs = rng.sample(eval_pairs, args.intermediate_max_eval_pairs)

    item_text = {(row["movie_id"], row["tag_id"]): row["text"] for row in items}
    model, tokenizer = load_model_and_tokenizer(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_ds = PairDataset(train_pairs, item_text)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_pair_collate(tokenizer, args.max_length),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history: list[dict[str, Any]] = []
    if not args.skip_initial_eval:
        initial_metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
        initial_metrics["epoch"] = 0
        initial_metrics["global_step"] = 0
        initial_metrics["step"] = 0
        initial_metrics["intermediate"] = False
        initial_metrics["train_loss"] = None
        history.append(initial_metrics)
        print(json.dumps(initial_metrics, indent=2))

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses: list[float] = []
        progress = tqdm(train_loader, desc=f"epoch {epoch}")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            scores = model_scores(model, batch, device)
            loss = pairwise_loss(scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            losses.append(float(loss.detach().cpu()))
            progress.set_postfix(loss=np.mean(losses[-50:]))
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
                metrics["epoch"] = epoch
                metrics["global_step"] = global_step
                metrics["step"] = global_step
                metrics["intermediate"] = True
                metrics["train_loss"] = float(np.mean(losses[-50:]))
                history.append(metrics)
                print(json.dumps(metrics, indent=2))
                model.train()

        metrics = evaluate(model, tokenizer, items, eval_pairs, args, device)
        metrics["epoch"] = epoch
        metrics["global_step"] = global_step
        metrics["step"] = global_step
        metrics["intermediate"] = False
        metrics["train_loss"] = float(np.mean(losses))
        history.append(metrics)
        print(json.dumps(metrics, indent=2))

    (args.output_dir / "metrics.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "args.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n", encoding="utf-8"
    )
    if args.save_model:
        model.save_pretrained(args.output_dir / "model")
        tokenizer.save_pretrained(args.output_dir / "model")


if __name__ == "__main__":
    main()
