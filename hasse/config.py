"""Load and validate concise experiment configuration files."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
EXPERIMENTS = ("scratch", "warmup", "base", "aux", "anchor", "full")


class ConfigError(ValueError):
    """Raised when an experiment configuration is incomplete or inconsistent."""


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"Missing configuration: {path}")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ConfigError(f"Configuration must be a mapping: {path}")
    return value


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _validate(name: str, config: dict[str, Any]) -> None:
    if config.get("name") != name:
        raise ConfigError(f"configs/{name}.yaml must contain name: {name}")

    seeds = config.get("seeds", {})
    expected_seeds = [41, 42, 43, 44]
    if seeds.get("data") != expected_seeds or seeds.get("train") != expected_seeds:
        raise ConfigError(f"{name}: paper grid requires data/train seeds {expected_seeds}")

    budgets = config.get("budgets")
    if not isinstance(budgets, dict) or not budgets:
        raise ConfigError(f"{name}: budgets must be a non-empty mapping")

    conditions = config.get("conditions")
    if not isinstance(conditions, list) or not conditions:
        raise ConfigError(f"{name}: conditions must be a non-empty list")
    if any(not isinstance(condition, dict) for condition in conditions):
        raise ConfigError(f"{name}: every condition must be a mapping")
    condition_names = [condition.get("name") for condition in conditions]
    if any(not isinstance(item, str) or not item for item in condition_names):
        raise ConfigError(f"{name}: every condition needs a non-empty name")
    if len(condition_names) != len(set(condition_names)):
        raise ConfigError(f"{name}: condition names must be unique")

    prefix = config.get("prefix", [])
    if not isinstance(prefix, list):
        raise ConfigError(f"{name}: prefix must be a list")

    for condition in conditions:
        condition_stages = condition.get("stages")
        if not isinstance(condition_stages, list) or not condition_stages:
            raise ConfigError(f"{name}/{condition['name']}: stages must be non-empty")
        stages = [*prefix, *condition_stages]
        for stage_index, stage in enumerate(stages, start=1):
            if not isinstance(stage, dict):
                raise ConfigError(
                    f"{name}/{condition['name']}/stage{stage_index}: stage must be a mapping"
                )
            has_data = "data" in stage
            has_parts = "parts" in stage
            if has_data == has_parts:
                raise ConfigError(
                    f"{name}/{condition['name']}/stage{stage_index}: "
                    "use exactly one of data or parts"
                )
            parts = stage["parts"] if has_parts else [stage]
            if not isinstance(parts, list) or not parts:
                raise ConfigError(
                    f"{name}/{condition['name']}/stage{stage_index}: parts must be non-empty"
                )
            for part in parts:
                if not isinstance(part, dict) or not isinstance(part.get("data"), str):
                    raise ConfigError(
                        f"{name}/{condition['name']}/stage{stage_index}: "
                        "every stage part needs a data selector"
                    )
                budget = part.get("budget")
                if budget not in budgets:
                    raise ConfigError(
                        f"{name}/{condition['name']}/stage{stage_index}: "
                        f"unknown budget {budget!r}"
                    )


def load_config(name: str, config_dir: Path = CONFIG_DIR) -> dict[str, Any]:
    """Return one validated experiment config merged with shared defaults."""

    if name not in EXPERIMENTS:
        raise ConfigError(f"Unknown experiment {name!r}; choose from {', '.join(EXPERIMENTS)}")
    common = _read(config_dir / "common.yaml")
    experiment = _read(config_dir / f"{name}.yaml")
    config = _merge(common, experiment)
    _validate(name, config)
    return config
