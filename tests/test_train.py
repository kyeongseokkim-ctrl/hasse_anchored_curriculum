from types import SimpleNamespace

import pytest
import torch

from hasse.train import (
    PairDataset,
    Stage,
    count_updates,
    item_texts,
    make_loader,
    make_state,
    train_stage,
)


class TinyTokenizer:
    values = {"good": 2, "bad": 1, "best": 3, "worst": 0}

    def __call__(self, texts, **kwargs):
        return {"input_ids": torch.tensor([[self.values[text]] for text in texts])}


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, input_ids):
        return SimpleNamespace(logits=input_ids.float() * self.weight)


ITEMS = [
    {"movie_id": "m", "tag_id": "p1", "text": "good"},
    {"movie_id": "m", "tag_id": "n1", "text": "bad"},
    {"movie_id": "m", "tag_id": "p2", "text": "best"},
    {"movie_id": "m", "tag_id": "n2", "text": "worst"},
]
PAIRS = [
    {"movie_id": "m", "pos_tag_id": "p1", "neg_tag_id": "n1", "tier_gap": 1},
    {"movie_id": "m", "pos_tag_id": "p2", "neg_tag_id": "n2", "tier_gap": 2},
]


def test_pair_dataset_resolves_item_text() -> None:
    dataset = PairDataset(PAIRS, item_texts(ITEMS))
    assert dataset[0] == {"pos_text": "good", "neg_text": "bad"}


def test_loader_shuffle_is_seeded() -> None:
    stage = Stage("tiny", PAIRS)
    first = list(
        make_loader(
            stage,
            item_texts(ITEMS),
            TinyTokenizer(),
            max_length=8,
            batch_size=1,
            seed=41,
        )
    )
    second = list(
        make_loader(
            stage,
            item_texts(ITEMS),
            TinyTokenizer(),
            max_length=8,
            batch_size=1,
            seed=41,
        )
    )
    assert [batch["input_ids"].tolist() for batch in first] == [
        batch["input_ids"].tolist() for batch in second
    ]


def test_update_count_uses_complete_final_batch() -> None:
    assert count_updates([Stage("a", PAIRS * 3)], batch_size=4) == 2


def test_scratch_uses_global_shuffle_after_initialization() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        torch.rand(17)
        before = torch.get_rng_state()
        loader = make_loader(
            Stage("scratch", PAIRS * 10), item_texts(ITEMS), TinyTokenizer(),
            max_length=8, batch_size=4, seed=None,
        )
        actual = [batch["input_ids"].tolist() for batch in loader]
        torch.set_rng_state(before)
        reference = torch.utils.data.DataLoader(
            loader.dataset, batch_size=4, shuffle=True, collate_fn=loader.collate_fn,
        )
        assert actual == [batch["input_ids"].tolist() for batch in reference]


def test_optimizer_and_scheduler_continue_between_stages() -> None:
    model = TinyModel()
    stages = [Stage("first", PAIRS), Stage("second", PAIRS)]
    state = make_state(
        model,
        learning_rate=0.1,
        weight_decay=0.0,
        planned_updates=2,
        warmup_updates=0,
    )
    results = []
    for index, stage in enumerate(stages, start=1):
        results.append(
            train_stage(
                model,
                TinyTokenizer(),
                stage,
                item_texts(ITEMS),
                state,
                torch.device("cpu"),
                stage_index=index,
                train_seed=41,
                batch_size=2,
                max_length=8,
                progress=False,
            )
        )

    assert [result.global_step for result in results] == [1, 2]
    assert state.global_step == 2
    assert model.weight.item() > 0.0
    assert results[0].mean_loss == pytest.approx(torch.log(torch.tensor(2.0)).item())


def test_branch_state_restores_before_scheduler_construction() -> None:
    model = TinyModel()
    original = make_state(
        model,
        learning_rate=0.1,
        weight_decay=0.0,
        planned_updates=10,
        warmup_updates=2,
    )
    original.optimizer.zero_grad(set_to_none=True)
    model.weight.grad = torch.tensor(1.0)
    original.optimizer.step()
    original.scheduler.step()

    restored = make_state(
        model,
        learning_rate=0.1,
        weight_decay=0.0,
        planned_updates=10,
        warmup_updates=2,
        optimizer_state=original.optimizer.state_dict(),
        scheduler_state=original.scheduler.state_dict(),
        global_step=1,
    )

    assert restored.global_step == 1
    assert restored.optimizer.state_dict()["state"]
    assert restored.optimizer.param_groups[0]["lr"] == 0.0
