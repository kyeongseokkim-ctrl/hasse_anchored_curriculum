from hasse.data import comparison_pairs
from hasse.select import (
    aux_budget,
    counts,
    hasse,
    keys,
    natural_budget,
    optimizer_steps,
    repeat_to_budget,
    resolve_budget,
    select_aux,
    select_ext,
    select_random,
    select_smallgap,
)


def graph(movie_id: str = "m") -> list[dict]:
    selected = {
        0: [("1", 0.9), ("2", 0.8)],
        1: [("3", 0.6), ("4", 0.5)],
        2: [("5", 0.3), ("6", 0.2)],
    }
    return comparison_pairs(movie_id, selected)


def test_natural_start_and_end_budgets() -> None:
    rows = graph()
    assert natural_budget(rows, "ext") == {"m": 4}
    assert natural_budget(rows, "hasse") == {"m": 8}
    assert len(hasse(rows)) == 8


def test_ext_uses_largest_gaps_then_cutoff_tie() -> None:
    result = select_ext(graph(), {"m": 6}, seed=41)
    assert len(result.rows) == 6
    assert result.gaps == {1: 2, 2: 4}
    assert select_ext(graph(), {"m": 6}, seed=41).rows == result.rows


def test_random_respects_exclusions() -> None:
    rows = graph()
    excluded = rows[:4]
    result = select_random(
        rows,
        {"m": 4},
        seed=41,
        exclude=excluded,
        allow_fallback=False,
    )
    assert len(result.rows) == 4
    assert not (keys(result.rows) & keys(excluded))


def test_smallgap_respects_range_and_budget() -> None:
    rows = graph()
    result = select_smallgap(rows, {"m": 6}, seed=41, min_gap=1, max_gap=2)
    assert len(result.rows) == 6
    assert set(result.gaps) <= {1, 2}


def test_aux_selectors_share_b() -> None:
    rows = [{**row, "tier_gap": 2} for row in graph()[:8]]
    margins = [-2.0, -0.2, 0.1, 0.3, 1.0, 2.0, 3.0, 4.0]
    scored = [{**row, "score_margin": margin} for row, margin in zip(rows, margins)]
    budget = aux_budget(scored, 0.25)
    assert budget == {"m": 2}

    selected = select_aux(scored, budget, seed=41)
    assert set(selected) == {"unc", "mis", "rnd", "ext"}
    assert all(counts(result.rows) == budget for result in selected.values())
    assert [row["score_margin"] for row in selected["mis"].rows] == [-2.0, -0.2]
    assert {row["score_margin"] for row in selected["unc"].rows} == {-0.2, 0.1}


def test_named_budgets_are_independent() -> None:
    rows = graph()
    scored = [
        {**row, "tier_gap": 2, "score_margin": (-1.0 if index < 4 else float(index))}
        for index, row in enumerate(rows)
    ]
    definitions = {
        "start": {"type": "selector_size", "selector": "ext"},
        "middle": {"type": "per_movie", "value": 7},
        "end": {"type": "selector_size", "selector": "hasse"},
        "aux": {
            "type": "per_movie_rule",
            "rule": "min",
            "values": ["mis_count", "unc_q25_count"],
            "uncertainty_quantile": 0.25,
        },
        "final": {"type": "sum", "values": ["end", "aux"]},
    }
    assert resolve_budget("start", definitions, rows) == {"m": 4}
    assert resolve_budget("middle", definitions, rows) == {"m": 7}
    assert resolve_budget("end", definitions, rows) == {"m": 8}
    assert resolve_budget("aux", definitions, rows, scored_rows=scored) == {"m": 4}
    assert resolve_budget("final", definitions, rows, scored_rows=scored) == {"m": 12}


def test_repeat_and_optimizer_budget() -> None:
    cover = hasse(graph())
    repeated = repeat_to_budget(cover, {"m": 11}, seed=41)
    assert len(repeated.rows) == 11
    assert optimizer_steps(5000, 32) == 157
    assert optimizer_steps(45000, 32) == 1407
