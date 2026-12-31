"""Exercise the paper's branch order with a real CPU optimizer and scheduler."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from hasse import run
from hasse.config import load_config
from hasse.data import comparison_pairs, write_jsonl


class TinyScorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.draws = []

    def forward(self, input_ids):
        if self.training:
            self.draws.append(torch.rand(()).item())
        return SimpleNamespace(logits=input_ids * self.weight)


@pytest.fixture
def execute(tmp_path, monkeypatch):
    tiers = {i: [(str(i), 1 - i / 5)] for i in range(5)}
    items = [
        dict(movie_id=movie, tag_id=str(i), text=str(i), relevance=1 - i / 5)
        for movie in ("train", "test")
        for i in tiers
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    for movie in ("train", "test"):
        write_jsonl(tmp_path / f"{movie}.jsonl", comparison_pairs(movie, tiers))

    def tokenize(texts, **kwargs):
        return {"input_ids": torch.tensor([float(t) for t in texts])[:, None]}

    def launch(condition, mode=""):
        config = load_config("full")
        config["budgets"]["middle"]["value"] = 1
        config["train"]["batch_size"] = 2
        monkeypatch.setattr(run, "load_config", lambda name: config)
        model = TinyScorer()
        monkeypatch.setattr(run, "load_model", lambda *a, **kw: (model, tokenize))
        args = [
            "hasse.run", "full", condition, "--data-seed", "41", "--train-seed", "42",
            "--device", "cpu", "--no-progress", "--data-dir", str(tmp_path),
            "--out", str(tmp_path / (mode or "target")),
        ]
        monkeypatch.setattr(sys, "argv", args + ([mode] if mode else []))
        return run.run(run.parse_args()), model.draws

    return launch


def test_target_replays_predecessors_and_group_labels_each_history(execute, capsys):
    target, draws = execute("hasse-mis")
    replay = json.loads((target / "run.json").read_text())
    assert replay["output"] == "target"
    assert replay["data_dir"] == target.parent.name
    assert replay["branch_order"] == ["hasse-unc", "hasse-mis"]
    capsys.readouterr()
    grouped, all_draws = execute("hasse-mis", "--group")
    assert draws == all_draws[: len(draws)]
    assert (target / "metrics.json").read_text() == (grouped / "metrics.json").read_text()

    order = ["hasse-unc", "hasse-mis", "hasse-rnd", "hasse-ext"]
    log = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["condition"] for row in log if row["stage_index"] == 3
            and row["event"] == "stage_end"] == order
    step = 2  # one Ext and one Rnd update
    for i, name in enumerate(order):
        path = grouped.parents[2] / name / "d41" / "t42"
        summary = json.loads((path / "run.json").read_text())
        history = json.loads((path / "metrics.json").read_text())
        assert summary["branch_order"] == order[: i + 1]
        assert summary["optimizer_start_step"] == step
        assert {row["condition"] for row in history} == {name}
        assert history[-2]["global_step"] == 2 and history[-2]["learning_rate"] == 0
        assert history[-1]["global_step"] == summary["actual_updates"]
        step += summary["stages"][-1]["steps"]
    assert len(all_draws) == step

    independent, fresh_draws = execute("hasse-mis", "--independent")
    summary = json.loads((independent / "run.json").read_text())
    assert summary["branch_order"] == ["hasse-mis"]
    assert summary["optimizer_start_step"] == 2
    assert fresh_draws[2] == draws[2] != draws[replay["optimizer_start_step"]]


def test_hasse_controls_reset_rng_but_carry_adamw(execute):
    path, draws = execute("hasse-match", "--group")
    summary = json.loads((path / "run.json").read_text())
    assert summary["branch_order"] == ["hasse-one", "hasse-match"]
    assert summary["optimizer_start_step"] == 4
    assert draws[2:4] == draws[4:6]  # repeat both Hasse-only batch draws
