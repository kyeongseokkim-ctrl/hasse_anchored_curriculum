from types import SimpleNamespace

import pytest
import torch

from hasse.eval import (
    evaluate,
    pair_accuracy_by_gap,
    ranking_metrics,
    score_items,
    score_pairs,
    switch_metrics,
)


class NumericTokenizer:
    def __call__(self, texts, **kwargs):
        return {"input_ids": torch.tensor([[float(text)] for text in texts])}


class IdentityModel(torch.nn.Module):
    def forward(self, input_ids):
        return SimpleNamespace(logits=input_ids)


ITEMS = [
    {"movie_id": "m", "tag_id": "a", "text": "3", "relevance": 0.9},
    {"movie_id": "m", "tag_id": "b", "text": "2", "relevance": 0.6},
    {"movie_id": "m", "tag_id": "c", "text": "1", "relevance": 0.1},
]
PAIRS = [
    {"movie_id": "m", "pos_tag_id": "a", "neg_tag_id": "b", "tier_gap": 1},
    {"movie_id": "m", "pos_tag_id": "a", "neg_tag_id": "c", "tier_gap": 2},
]


def test_score_items_scores_each_item() -> None:
    scores = score_items(
        IdentityModel(),
        NumericTokenizer(),
        ITEMS,
        torch.device("cpu"),
        batch_size=2,
        max_length=96,
        progress=False,
    )
    assert scores == {("m", "a"): 3.0, ("m", "b"): 2.0, ("m", "c"): 1.0}


def test_pair_accuracy_counts_ties_as_incorrect() -> None:
    scores = {("m", "a"): 2.0, ("m", "b"): 1.0, ("m", "c"): 2.0}
    metrics = pair_accuracy_by_gap(PAIRS, scores)
    assert metrics["pair_acc_full"] == 0.5
    assert metrics["pair_acc_gap_1"] == 1.0
    assert metrics["pair_acc_gap_2"] == 0.0
    assert metrics["num_pairs_gap_1"] == 1


def test_switch_slopes_include_large_negative_margins() -> None:
    scores = {("m", "a"): 0.0, ("m", "b"): 0.0, ("m", "c"): 1000.0}
    metrics = switch_metrics(PAIRS, scores)
    assert metrics["switch_slope_mean_gap_1"] == 0.5
    assert metrics["switch_slope_mean_gap_2"] == 1.0
    assert metrics["switch_margin_mean_gap_2"] == -1000.0


def test_perfect_ranking_metrics_equal_one() -> None:
    scores = {("m", "a"): 3.0, ("m", "b"): 2.0, ("m", "c"): 1.0}
    metrics = ranking_metrics(ITEMS, scores, ks=(2, 3))
    assert metrics == pytest.approx(
        {
            "spearman_mean": 1.0,
            "kendall_mean": 1.0,
            "ndcg_at_2": 1.0,
            "ndcg_at_3": 1.0,
        }
    )


def test_pair_scoring_attaches_aux_fields() -> None:
    scores = {("m", "a"): 0.5, ("m", "b"): 1.0, ("m", "c"): 0.0}
    scored = score_pairs(PAIRS, scores)
    assert scored[0]["score_margin"] == -0.5
    assert scored[0]["abs_score_margin"] == 0.5
    assert scored[0]["misranked"] is True


def test_evaluate_returns_the_six_paper_metrics() -> None:
    metrics = evaluate(
        IdentityModel(),
        NumericTokenizer(),
        ITEMS,
        PAIRS,
        torch.device("cpu"),
        batch_size=2,
        max_length=96,
        progress=False,
    )
    assert metrics["pair_acc_full"] == 1.0
    assert metrics["pair_acc_gap_1"] == 1.0
    assert metrics["spearman_mean"] == pytest.approx(1.0)
    assert metrics["kendall_mean"] == pytest.approx(1.0)
    assert metrics["ndcg_at_10"] == pytest.approx(1.0)
    assert metrics["ndcg_at_20"] == pytest.approx(1.0)
