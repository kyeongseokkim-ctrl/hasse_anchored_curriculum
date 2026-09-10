"""Scalar text scorer and pairwise preference loss."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

os.environ.setdefault("USE_TF", "0")

from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402


def load_model(
    name: str | Path,
    *,
    revision: str | None = None,
    local_files_only: bool = False,
) -> tuple[torch.nn.Module, Any]:
    """Load a tokenizer and a one-logit sequence-classification model."""

    source = str(name)
    revision_args = {"revision": revision} if revision else {}
    tokenizer = AutoTokenizer.from_pretrained(
        source,
        local_files_only=local_files_only,
        **revision_args,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=1,
        problem_type="regression",
        local_files_only=local_files_only,
        **revision_args,
    )
    return model, tokenizer


def collate_pairs(
    pairs: list[Mapping[str, str]],
    tokenizer: Any,
    max_length: int,
) -> Mapping[str, torch.Tensor]:
    """Tokenize pair texts in positive, negative, positive, negative order."""

    texts = [text for pair in pairs for text in (pair["pos_text"], pair["neg_text"])]
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def model_scores(
    model: torch.nn.Module,
    batch: Mapping[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Return one scalar score for every tokenized text."""

    inputs = {name: value.to(device) for name, value in batch.items()}
    return model(**inputs).logits.squeeze(-1)


def pairwise_loss(scores: torch.Tensor) -> torch.Tensor:
    """Bradley--Terry loss for interleaved positive and negative scores."""

    if scores.ndim != 1 or scores.numel() % 2:
        raise ValueError("scores must be a one-dimensional tensor with even length")
    positive = scores[0::2]
    negative = scores[1::2]
    return F.softplus(-(positive - negative)).mean()


def save_model(model: torch.nn.Module, tokenizer: Any, output: Path) -> None:
    """Save a Transformers-compatible model and tokenizer checkpoint."""

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
