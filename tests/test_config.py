from pathlib import Path

import pytest

from hasse.config import ConfigError, EXPERIMENTS, ROOT, display_path, load_config


def test_display_path_omits_machine_specific_parents():
    assert display_path(ROOT / "runs" / "example") == "runs/example"
    assert display_path(ROOT.parent / "private" / "ml-25m") == "ml-25m"


def test_all_configs_load() -> None:
    for name in EXPERIMENTS:
        config = load_config(name)
        assert config["name"] == name
        assert len(config["seeds"]["data"]) == 4
        assert len(config["seeds"]["train"]) == 4


def test_condition_names_are_path_safe() -> None:
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-")
    for name in EXPERIMENTS:
        for condition in load_config(name)["conditions"]:
            assert set(condition["name"]) <= allowed


def test_unknown_experiment_fails() -> None:
    with pytest.raises(ConfigError, match="Unknown experiment"):
        load_config("unknown", Path("configs"))


def test_paper_constants() -> None:
    config = load_config("base")
    assert config["data"] == {
        "train_movies": 50,
        "test_movies": 20,
        "tags_per_movie": 100,
        "tiers": 10,
    }
    assert config["budgets"]["start"] == {
        "type": "selector_size",
        "selector": "ext",
    }
    assert config["budgets"]["middle"] == {"type": "per_movie", "value": 900}
    assert config["budgets"]["end"] == {
        "type": "selector_size",
        "selector": "hasse",
    }
    assert config["budgets"]["aux"]["rule"] == "min"
    assert config["budgets"]["aux"]["values"] == ["mis_count", "unc_q25_count"]
    assert config["schedule"] == {"planned_updates": 2971, "warmup_updates": 178}
    assert load_config("aux")["schedule"] == {
        "planned_updates": 2971,
        "warmup_updates": 178,
    }


def test_data_and_budget_are_separate() -> None:
    for name in EXPERIMENTS:
        config = load_config(name)
        prefix = config.get("prefix", [])
        for condition in config["conditions"]:
            stages = [*prefix, *condition["stages"]]
            for stage in stages:
                for part in stage.get("parts", [stage]):
                    assert "match" not in part
                    assert "budget" in part
