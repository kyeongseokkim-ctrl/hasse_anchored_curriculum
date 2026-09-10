"""Pair selectors and budget rules, independent of the training loop."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

import numpy as np


Pair = dict[str, Any]
PairKey = tuple[str, str, str]
Budget = dict[str, int]


@dataclass(frozen=True)
class Selection:
    """Selected rows plus facts needed to audit how they were selected."""

    rows: list[Pair]
    budget: Budget
    gaps: dict[int, int]
    fallback_movies: tuple[str, ...] = ()


def pair_key(row: Mapping[str, Any]) -> PairKey:
    return str(row["movie_id"]), str(row["pos_tag_id"]), str(row["neg_tag_id"])


def by_movie(rows: Iterable[Pair]) -> dict[str, list[Pair]]:
    grouped: dict[str, list[Pair]] = defaultdict(list)
    for row in rows:
        grouped[str(row["movie_id"])].append(row)
    return dict(grouped)


def counts(rows: Iterable[Pair]) -> Budget:
    return dict(Counter(str(row["movie_id"]) for row in rows))


def gap_counts(rows: Iterable[Pair]) -> dict[int, int]:
    result = Counter(int(row["tier_gap"]) for row in rows)
    return dict(sorted(result.items()))


def keys(rows: Iterable[Pair]) -> set[PairKey]:
    return {pair_key(row) for row in rows}


def hasse(rows: Iterable[Pair]) -> list[Pair]:
    """Return the complete gap-1 cover set."""

    return [row for row in rows if int(row["tier_gap"]) == 1]


def non_hasse(rows: Iterable[Pair]) -> list[Pair]:
    return [row for row in rows if int(row["tier_gap"]) != 1]


def natural_budget(rows: Iterable[Pair], selector: str) -> Budget:
    """Compute the natural per-movie size of Ext or Hasse."""

    grouped = by_movie(rows)
    if selector == "hasse":
        return {
            movie_id: sum(int(row["tier_gap"]) == 1 for row in movie_rows)
            for movie_id, movie_rows in grouped.items()
        }
    if selector == "ext":
        result: Budget = {}
        for movie_id, movie_rows in grouped.items():
            maximum = max(int(row["tier_gap"]) for row in movie_rows)
            result[movie_id] = sum(int(row["tier_gap"]) == maximum for row in movie_rows)
        return result
    raise ValueError(f"No natural-size rule for selector {selector!r}")


def aux_budget(
    scored_rows: Iterable[Pair],
    uncertainty_quantile: float = 0.25,
    *,
    margin_key: str = "score_margin",
) -> Budget:
    """Compute b_x after removing Hasse pairs from a scored candidate pool."""

    if not 0.0 <= uncertainty_quantile <= 1.0:
        raise ValueError("uncertainty_quantile must lie in [0, 1]")
    scored_rows = list(scored_rows)
    candidates = non_hasse(scored_rows)
    result: Budget = {}
    for movie_id, movie_rows in by_movie(candidates).items():
        margins = np.asarray([float(row[margin_key]) for row in movie_rows], dtype=np.float64)
        threshold = float(np.quantile(np.abs(margins), uncertainty_quantile))
        mis_count = int(np.sum(margins < 0.0))
        unc_count = int(np.sum(np.abs(margins) <= threshold))
        result[movie_id] = min(mis_count, unc_count)
    return result


def resolve_budget(
    name: str,
    definitions: Mapping[str, Mapping[str, Any]],
    source_rows: list[Pair],
    *,
    scored_rows: list[Pair] | None = None,
    _stack: tuple[str, ...] = (),
) -> Budget:
    """Resolve a named YAML budget to per-movie counts."""

    if name in _stack:
        raise ValueError(f"Cyclic budget definition: {' -> '.join((*_stack, name))}")
    if name not in definitions:
        raise KeyError(f"Unknown budget: {name}")
    definition = definitions[name]
    budget_type = definition.get("type")
    movie_ids = by_movie(source_rows)

    if budget_type == "selector_size":
        return natural_budget(source_rows, str(definition["selector"]))
    if budget_type == "per_movie":
        value = int(definition["value"])
        if value < 0:
            raise ValueError(f"Budget {name} must be non-negative")
        return {movie_id: value for movie_id in movie_ids}
    if budget_type == "per_movie_rule":
        if scored_rows is None:
            raise ValueError(f"Budget {name} requires scored rows")
        if definition.get("rule") != "min" or definition.get("values") != [
            "mis_count",
            "unc_q25_count",
        ]:
            raise ValueError(f"Unsupported dynamic budget rule: {definition}")
        return aux_budget(
            scored_rows,
            float(definition.get("uncertainty_quantile", 0.25)),
        )
    if budget_type == "sum":
        parts = [
            resolve_budget(
                part,
                definitions,
                source_rows,
                scored_rows=scored_rows,
                _stack=(*_stack, name),
            )
            for part in definition.get("values", [])
        ]
        return {
            movie_id: sum(part.get(movie_id, 0) for part in parts)
            for movie_id in movie_ids
        }
    raise ValueError(f"Unsupported budget type {budget_type!r} for {name}")


def select_ext(rows: list[Pair], budget: Mapping[str, int], seed: int) -> Selection:
    """Take largest gaps first and randomize only a cutoff-gap tie."""

    grouped = by_movie(rows)
    selected: list[Pair] = []
    for movie_index, movie_id in enumerate(sorted(budget)):
        target = int(budget[movie_id])
        if target < 0:
            raise ValueError(f"Negative Ext budget for movie {movie_id}")
        bands: dict[int, list[Pair]] = defaultdict(list)
        for row in grouped.get(movie_id, []):
            bands[int(row["tier_gap"])].append(row)
        if sum(map(len, bands.values())) < target:
            raise ValueError(f"Movie {movie_id} has too few pairs for Ext budget {target}")

        movie_selected: list[Pair] = []
        rng = random.Random(seed * 1_000_003 + movie_index)
        for gap in sorted(bands, reverse=True):
            remaining = target - len(movie_selected)
            if remaining <= 0:
                break
            band = bands[gap]
            movie_selected.extend(band if len(band) <= remaining else rng.sample(band, remaining))
        selected.extend(movie_selected)

    return Selection(selected, dict(budget), gap_counts(selected))


def select_random(
    rows: list[Pair],
    budget: Mapping[str, int],
    seed: int,
    *,
    exclude: Iterable[Pair] = (),
    allow_fallback: bool = True,
) -> Selection:
    """Sample independently per movie, optionally excluding earlier stages."""

    grouped = by_movie(rows)
    excluded = keys(exclude)
    rng = random.Random(seed)
    selected: list[Pair] = []
    fallback: list[str] = []
    for movie_id in sorted(budget):
        target = int(budget[movie_id])
        original = grouped.get(movie_id, [])
        pool = [row for row in original if pair_key(row) not in excluded]
        if len(pool) < target and allow_fallback:
            pool = original
            fallback.append(movie_id)
        if target < 0 or len(pool) < target:
            raise ValueError(
                f"Movie {movie_id} has {len(pool)} eligible random pairs; {target} required"
            )
        selected.extend(rng.sample(pool, target))
    return Selection(selected, dict(budget), gap_counts(selected), tuple(fallback))


def select_smallgap(
    rows: list[Pair],
    budget: Mapping[str, int],
    seed: int,
    *,
    min_gap: int = 1,
    max_gap: int = 3,
    exclude: Iterable[Pair] = (),
    allow_fallback: bool = True,
) -> Selection:
    """Round-robin sample across the configured local gap bands."""

    if min_gap > max_gap:
        raise ValueError("min_gap must not exceed max_gap")
    grouped = by_movie(rows)
    excluded = keys(exclude)
    rng = random.Random(seed)
    selected: list[Pair] = []
    fallback: list[str] = []

    for movie_id in sorted(budget):
        target = int(budget[movie_id])
        local = [
            row
            for row in grouped.get(movie_id, [])
            if min_gap <= int(row["tier_gap"]) <= max_gap
        ]
        pool = [row for row in local if pair_key(row) not in excluded]
        if len(pool) < target and allow_fallback:
            pool = local
            fallback.append(movie_id)
        if target < 0 or len(pool) < target:
            raise ValueError(
                f"Movie {movie_id} has {len(pool)} eligible small-gap pairs; {target} required"
            )

        bands = {gap: [] for gap in range(min_gap, max_gap + 1)}
        for row in pool:
            bands[int(row["tier_gap"])].append(row)
        for band in bands.values():
            rng.shuffle(band)
        movie_selected: list[Pair] = []
        while len(movie_selected) < target:
            progressed = False
            for gap in range(min_gap, max_gap + 1):
                if bands[gap]:
                    movie_selected.append(bands[gap].pop())
                    progressed = True
                    if len(movie_selected) == target:
                        break
            if not progressed:
                break
        selected.extend(movie_selected)

    return Selection(selected, dict(budget), gap_counts(selected), tuple(fallback))


def select_aux(
    scored_rows: list[Pair],
    budget: Mapping[str, int],
    seed: int,
    *,
    margin_key: str = "score_margin",
) -> dict[str, Selection]:
    """Select Unc, Mis, Rnd, and Ext under one shared per-movie budget b."""

    grouped = by_movie(non_hasse(scored_rows))
    rng = random.Random(seed)
    output: dict[str, list[Pair]] = {name: [] for name in ("unc", "mis", "rnd", "ext")}
    for movie_id in sorted(budget):
        target = int(budget[movie_id])
        rows = grouped.get(movie_id, [])
        mis_pool = [row for row in rows if float(row[margin_key]) < 0.0]
        if target > len(rows) or target > len(mis_pool):
            raise ValueError(f"Movie {movie_id} cannot satisfy Aux budget {target}")
        output["mis"].extend(
            sorted(mis_pool, key=lambda row: (float(row[margin_key]), pair_key(row)))[:target]
        )
        output["unc"].extend(
            sorted(rows, key=lambda row: (abs(float(row[margin_key])), pair_key(row)))[:target]
        )
        output["rnd"].extend(rng.sample(rows, target))
        output["ext"].extend(
            sorted(rows, key=lambda row: (-int(row["tier_gap"]), pair_key(row)))[:target]
        )

    return {
        name: Selection(selected, dict(budget), gap_counts(selected))
        for name, selected in output.items()
    }


def repeat_to_budget(
    rows: list[Pair],
    budget: Mapping[str, int],
    seed: int,
) -> Selection:
    """Repeat rows per movie to reach a larger presentation budget."""

    grouped = by_movie(rows)
    rng = random.Random(seed)
    selected: list[Pair] = []
    for movie_id in sorted(budget):
        target = int(budget[movie_id])
        pool = grouped.get(movie_id, [])
        if target and not pool:
            raise ValueError(f"Movie {movie_id} has no rows to repeat")
        full_repeats, remainder = divmod(target, len(pool)) if pool else (0, 0)
        selected.extend(row for _ in range(full_repeats) for row in pool)
        if remainder:
            selected.extend(rng.sample(pool, remainder))
    return Selection(selected, dict(budget), gap_counts(selected))


def optimizer_steps(pair_count: int, batch_size: int, passes: int = 1) -> int:
    if pair_count < 0 or batch_size < 1 or passes < 1:
        raise ValueError("pair_count must be non-negative; batch_size and passes positive")
    return math.ceil(pair_count / batch_size) * passes
