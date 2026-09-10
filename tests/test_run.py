from hasse.data import comparison_pairs
from hasse.run import PairBuilder, needs_scores


def graph() -> list[dict]:
    selected = {
        0: [("1", 0.9), ("2", 0.8)],
        1: [("3", 0.6), ("4", 0.5)],
        2: [("5", 0.3), ("6", 0.2)],
    }
    return comparison_pairs("m", selected)


def config() -> dict:
    return {
        "budgets": {
            "start": {"type": "selector_size", "selector": "ext"},
            "middle": {"type": "per_movie", "value": 4},
            "end": {"type": "selector_size", "selector": "hasse"},
            "aux": {
                "type": "per_movie_rule",
                "rule": "min",
                "values": ["mis_count", "unc_q25_count"],
                "uncertainty_quantile": 0.25,
            },
            "final": {"type": "sum", "values": ["end", "aux"]},
        },
        "selectors": {"smallgap": {"min_gap": 1, "max_gap": 2}},
    }


def test_base_stage_specs_resolve_to_expected_budgets() -> None:
    builder = PairBuilder("base", config(), graph(), data_seed=41, train_seed=42)
    definitions = [
        {"data": "ext", "budget": "start"},
        {"data": "rnd", "budget": "middle"},
        {"data": "hasse", "budget": "end"},
    ]
    used = []
    stages = []
    for index, definition in enumerate(definitions, start=1):
        stage, _ = builder.stage(definition, stage_index=index, used=used)
        stages.append(stage)
        used.extend(stage.pairs)

    assert [len(stage.pairs) for stage in stages] == [4, 4, 8]
    assert {row["tier_gap"] for row in stages[0].pairs} == {2}
    assert {row["tier_gap"] for row in stages[2].pairs} == {1}


def test_aux_and_repeated_hasse_use_the_checkpoint_budget() -> None:
    rows = graph()
    margins = iter([-2.0, -0.2, 0.1, 3.0])
    scored = [
        {
            **row,
            "score_margin": next(margins) if row["tier_gap"] == 2 else 1.0,
        }
        for row in rows
    ]
    builder = PairBuilder("full", config(), rows, data_seed=41, train_seed=42)
    builder.attach_scores(scored)
    stage, _ = builder.stage(
        {"data": "hasse", "budget": "final", "sampling": "repeat"},
        stage_index=3,
        used=[],
    )
    assert builder.budget("aux") == {"m": 1}
    assert len(stage.pairs) == 9


def test_dynamic_stage_detection() -> None:
    assert needs_scores({"data": "aux-unc", "budget": "aux"})
    assert needs_scores({"data": "hasse", "budget": "final", "sampling": "repeat"})
    assert not needs_scores({"data": "hasse", "budget": "end"})
