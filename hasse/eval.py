"""Held-out pair accuracy, ranking metrics, and checkpoint scoring."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping

import numpy as np
import torch
from scipy.stats import kendalltau, spearmanr
from tqdm.auto import tqdm

from .model import model_scores
from .select import Pair


ItemKey = tuple[str, str]
Scores = dict[ItemKey, float]


@torch.no_grad()
def score_items(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[Mapping[str, Any]],
    device: torch.device,
    *,
    batch_size: int,
    max_length: int,
    progress: bool = True,
) -> Scores:
    """Score every (movie, tag) item once."""

    model.eval()
    scores: Scores = {}
    starts = tqdm(
        range(0, len(items), batch_size),
        desc="score items",
        disable=not progress,
    )
    for start in starts:
        chunk = items[start : start + batch_size]
        encoded = tokenizer(
            [str(row["text"]) for row in chunk],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model_scores(model, encoded, device).detach().cpu().numpy()
        for row, score in zip(chunk, logits):
            key = str(row["movie_id"]), str(row["tag_id"])
            scores[key] = float(score)
    return scores


def score_pairs(pairs: list[Pair], scores: Mapping[ItemKey, float]) -> list[Pair]:
    """Attach checkpoint scores and margins for Aux selection."""

    result: list[Pair] = []
    for row in pairs:
        movie_id = str(row["movie_id"])
        positive = float(scores[(movie_id, str(row["pos_tag_id"]))])
        negative = float(scores[(movie_id, str(row["neg_tag_id"]))])
        margin = positive - negative
        result.append(
            {
                **row,
                "pos_score": positive,
                "neg_score": negative,
                "score_margin": margin,
                "abs_score_margin": abs(margin),
                "misranked": margin < 0.0,
            }
        )
    return result


def switch_metrics(pairs: list[Pair], scores: Scores) -> dict[str, float | int]:
    """Logistic gradient factors over the full training graph at the Rnd switch."""
    margins: dict[int, list[float]] = defaultdict(list)
    for row in pairs:
        movie = str(row["movie_id"])
        delta = scores[movie, str(row["pos_tag_id"])] - scores[movie, str(row["neg_tag_id"])]
        margins[int(row["tier_gap"])].append(delta)

    def slope(delta: float) -> float:
        z = math.exp(-abs(delta))
        return (z if delta >= 0 else 1.0) / (1.0 + z)

    result = {}
    for gap, values in sorted(margins.items()):
        n = len(values)
        result[f"switch_num_pairs_gap_{gap}"] = n
        result[f"switch_margin_mean_gap_{gap}"] = sum(values) / n
        result[f"switch_slope_mean_gap_{gap}"] = sum(map(slope, values)) / n
        result[f"switch_positive_margin_rate_gap_{gap}"] = sum(v > 0 for v in values) / n
    return result


def pair_accuracy_by_gap(
    pairs: list[Pair],
    scores: Mapping[ItemKey, float],
) -> dict[str, float | int]:
    """Compute micro pair accuracy overall and separately for every gap."""

    correct_total = 0
    correct_by_gap: dict[int, list[int]] = defaultdict(list)
    for row in pairs:
        movie_id = str(row["movie_id"])
        positive = scores[(movie_id, str(row["pos_tag_id"]))]
        negative = scores[(movie_id, str(row["neg_tag_id"]))]
        correct = int(positive > negative)
        correct_total += correct
        correct_by_gap[int(row["tier_gap"])].append(correct)

    metrics: dict[str, float | int] = {"pair_acc_full": correct_total / len(pairs)}
    for gap, values in sorted(correct_by_gap.items()):
        metrics[f"pair_acc_gap_{gap}"] = float(np.mean(values))
        metrics[f"num_pairs_gap_{gap}"] = len(values)
    return metrics


def dcg(relevances: list[float]) -> float:
    return sum(
        (2.0**relevance - 1.0) / math.log2(index + 2.0)
        for index, relevance in enumerate(relevances)
    )


def ranking_metrics(
    items: list[Mapping[str, Any]],
    scores: Mapping[ItemKey, float],
    *,
    ks: tuple[int, ...] = (10, 20),
) -> dict[str, float]:
    """Compute per-movie ranking metrics and macro-average over movies."""

    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in items:
        grouped[str(row["movie_id"])].append(row)

    spearman_values: list[float] = []
    kendall_values: list[float] = []
    ndcg_values: dict[int, list[float]] = {k: [] for k in ks}

    for movie_items in grouped.values():
        truth = np.asarray([float(row["relevance"]) for row in movie_items])
        predicted = np.asarray(
            [scores[(str(row["movie_id"]), str(row["tag_id"]))] for row in movie_items]
        )

        spearman = spearmanr(truth, predicted).correlation
        kendall = kendalltau(truth, predicted).correlation
        if not np.isnan(spearman):
            spearman_values.append(float(spearman))
        if not np.isnan(kendall):
            kendall_values.append(float(kendall))

        predicted_order = np.argsort(-predicted)
        ideal_order = np.argsort(-truth)
        for k in ks:
            cutoff = min(k, len(movie_items))
            actual = dcg([float(truth[index]) for index in predicted_order[:cutoff]])
            ideal = dcg([float(truth[index]) for index in ideal_order[:cutoff]])
            ndcg_values[k].append(actual / ideal if ideal > 0 else 0.0)

    metrics = {
        "spearman_mean": float(np.mean(spearman_values)),
        "kendall_mean": float(np.mean(kendall_values)),
    }
    metrics.update(
        {f"ndcg_at_{k}": float(np.mean(values)) for k, values in ndcg_values.items()}
    )
    return metrics


def evaluate(
    model: torch.nn.Module,
    tokenizer: Any,
    items: list[Mapping[str, Any]],
    pairs: list[Pair],
    device: torch.device,
    *,
    batch_size: int,
    max_length: int,
    ranking: bool = True,
    progress: bool = True,
) -> dict[str, float | int]:
    """Score the held-out movies and compute the paper metrics."""

    movie_ids = {str(row["movie_id"]) for row in pairs}
    if ranking:
        scoring_items = [row for row in items if str(row["movie_id"]) in movie_ids]
    else:
        needed = {
            (str(row["movie_id"]), str(tag_id))
            for row in pairs
            for tag_id in (row["pos_tag_id"], row["neg_tag_id"])
        }
        scoring_items = [
            row
            for row in items
            if (str(row["movie_id"]), str(row["tag_id"])) in needed
        ]

    scores = score_items(
        model,
        tokenizer,
        scoring_items,
        device,
        batch_size=batch_size,
        max_length=max_length,
        progress=progress,
    )
    metrics = pair_accuracy_by_gap(pairs, scores)
    if ranking:
        metrics.update(ranking_metrics(scoring_items, scores))
    return metrics
