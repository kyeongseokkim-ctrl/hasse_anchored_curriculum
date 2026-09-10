from types import SimpleNamespace

import pytest
import torch

from hasse.model import collate_pairs, model_scores, pairwise_loss


class FakeTokenizer:
    def __init__(self):
        self.texts = []

    def __call__(self, texts, **kwargs):
        self.texts = list(texts)
        return {"input_ids": torch.arange(len(texts)).unsqueeze(1)}


class FakeModel(torch.nn.Module):
    def forward(self, input_ids):
        return SimpleNamespace(logits=input_ids.float())


def test_pair_collation_preserves_interleaved_order() -> None:
    tokenizer = FakeTokenizer()
    batch = collate_pairs(
        [
            {"pos_text": "p1", "neg_text": "n1"},
            {"pos_text": "p2", "neg_text": "n2"},
        ],
        tokenizer,
        max_length=96,
    )
    assert tokenizer.texts == ["p1", "n1", "p2", "n2"]
    assert batch["input_ids"].squeeze(1).tolist() == [0, 1, 2, 3]


def test_model_scores_returns_one_score_per_text() -> None:
    batch = {"input_ids": torch.tensor([[1], [2], [3], [4]])}
    scores = model_scores(FakeModel(), batch, torch.device("cpu"))
    assert scores.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_pairwise_loss_matches_bradley_terry_objective() -> None:
    scores = torch.tensor([2.0, 1.0, -1.0, -1.0])
    expected = (torch.nn.functional.softplus(torch.tensor(-1.0)) + torch.log(torch.tensor(2.0))) / 2
    assert pairwise_loss(scores) == pytest.approx(expected)


def test_pairwise_loss_rejects_non_pairs() -> None:
    with pytest.raises(ValueError, match="even length"):
        pairwise_loss(torch.tensor([1.0, 0.0, -1.0]))
