"""Continuous pairwise training shared by all curriculum conditions."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import get_linear_schedule_with_warmup

from .model import collate_pairs, model_scores, pairwise_loss
from .select import Pair, optimizer_steps


ItemKey = tuple[str, str]


@dataclass(frozen=True)
class Stage:
    """One ordered training stage and its selected comparison pairs."""

    name: str
    pairs: list[Pair]


@dataclass
class TrainState:
    """Optimizer state that remains continuous across curriculum stages."""

    optimizer: torch.optim.Optimizer
    scheduler: Any
    global_step: int = 0


@dataclass(frozen=True)
class StageResult:
    name: str
    pairs: int
    steps: int
    mean_loss: float
    global_step: int


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch before model initialization."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def item_texts(items: list[Mapping[str, Any]]) -> dict[ItemKey, str]:
    return {
        (str(row["movie_id"]), str(row["tag_id"])): str(row["text"])
        for row in items
    }


class PairDataset(Dataset[dict[str, str]]):
    def __init__(self, pairs: list[Pair], texts: Mapping[ItemKey, str]):
        self.pairs = pairs
        self.texts = texts

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, str]:
        row = self.pairs[index]
        movie_id = str(row["movie_id"])
        return {
            "pos_text": self.texts[(movie_id, str(row["pos_tag_id"]))],
            "neg_text": self.texts[(movie_id, str(row["neg_tag_id"]))],
        }


def make_loader(
    stage: Stage,
    texts: Mapping[ItemKey, str],
    tokenizer: Any,
    *,
    max_length: int,
    batch_size: int,
    seed: int | None,
) -> DataLoader:
    """Build a reproducibly shuffled loader for one stage."""

    # Scratch originally used the global stream after head initialization.
    generator = None if seed is None else torch.Generator().manual_seed(seed)

    def collate(batch: list[Mapping[str, str]]) -> Mapping[str, torch.Tensor]:
        return collate_pairs(batch, tokenizer, max_length)

    return DataLoader(
        PairDataset(stage.pairs, texts),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collate,
    )


def count_updates(stages: list[Stage], batch_size: int, passes: int = 1) -> int:
    return sum(optimizer_steps(len(stage.pairs), batch_size, passes) for stage in stages)


def make_state(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    planned_updates: int,
    warmup_updates: int,
    optimizer_state: Mapping[str, Any] | None = None,
    scheduler_state: Mapping[str, Any] | None = None,
    global_step: int = 0,
) -> TrainState:
    """Create the single optimizer and scheduler shared by all stages."""

    if planned_updates < 1:
        raise ValueError("planned_updates must be positive")
    if not 0 <= warmup_updates <= planned_updates:
        raise ValueError("warmup_updates must lie between zero and planned_updates")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    # Restore the optimizer before constructing the scheduler. This preserves
    # the original branch semantics used by the paper's multi-condition runs.
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_updates,
        num_training_steps=planned_updates,
    )
    if scheduler_state is not None:
        scheduler.load_state_dict(scheduler_state)
    return TrainState(optimizer=optimizer, scheduler=scheduler, global_step=global_step)


def learning_rate(state: TrainState) -> float:
    return float(state.optimizer.param_groups[0]["lr"])


def train_stage(
    model: torch.nn.Module,
    tokenizer: Any,
    stage: Stage,
    texts: Mapping[ItemKey, str],
    state: TrainState,
    device: torch.device,
    *,
    stage_index: int,
    train_seed: int,
    batch_size: int,
    max_length: int,
    passes: int = 1,
    gradient_clip: float = 1.0,
    progress: bool = True,
    global_shuffle: bool = False,
    on_step: Callable[[int, int, float, float], None] | None = None,
) -> StageResult:
    """Train one stage without resetting the model, optimizer, or scheduler."""

    if stage_index < 1 or passes < 1:
        raise ValueError("stage_index and passes must be positive")
    if gradient_clip <= 0:
        raise ValueError("gradient_clip must be positive")
    loader = make_loader(
        stage,
        texts,
        tokenizer,
        max_length=max_length,
        batch_size=batch_size,
        seed=None if global_shuffle else train_seed + stage_index * 1000,
    )
    losses: list[float] = []
    local_step = 0

    for pass_index in range(1, passes + 1):
        model.train()
        batches = tqdm(
            loader,
            desc=f"{stage.name} pass {pass_index}",
            disable=not progress,
        )
        for batch in batches:
            state.optimizer.zero_grad(set_to_none=True)
            scores = model_scores(model, batch, device)
            loss = pairwise_loss(scores)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            state.optimizer.step()
            state.scheduler.step()

            value = float(loss.detach().cpu())
            losses.append(value)
            local_step += 1
            state.global_step += 1
            recent_loss = float(np.mean(losses[-50:]))
            batches.set_postfix(loss=recent_loss, lr=learning_rate(state))
            if on_step is not None:
                on_step(state.global_step, local_step, recent_loss, float(np.mean(losses)))
                model.train()

    return StageResult(
        name=stage.name,
        pairs=len(stage.pairs),
        steps=local_step,
        mean_loss=float(np.mean(losses)),
        global_step=state.global_step,
    )
