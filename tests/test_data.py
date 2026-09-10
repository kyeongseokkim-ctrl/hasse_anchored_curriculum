import random

from hasse.data import comparison_pairs, sample_tags, tier_sizes


def test_tier_sizes_are_balanced() -> None:
    assert tier_sizes(10, 3) == [4, 3, 3]
    assert tier_sizes(100, 10) == [10] * 10


def test_comparison_graph_counts() -> None:
    selected = {
        0: [("1", 0.9), ("2", 0.8)],
        1: [("3", 0.6), ("4", 0.5)],
        2: [("5", 0.3), ("6", 0.2)],
    }
    rows = comparison_pairs("m", selected)
    assert len(rows) == 12
    assert sum(row["tier_gap"] == 1 for row in rows) == 8
    assert sum(row["tier_gap"] == 2 for row in rows) == 4


def test_paper_graph_counts() -> None:
    selected = {
        tier: [
            (f"{tier}-{index}", 1.0 - tier / 10 - index / 1000)
            for index in range(10)
        ]
        for tier in range(10)
    }
    rows = comparison_pairs("m", selected)
    assert len(rows) == 4500
    assert sum(row["tier_gap"] == 1 for row in rows) == 900


def test_tag_sampling_is_seeded() -> None:
    tiers = {
        tier: [(str(tier * 10 + index), float(index)) for index in range(5)]
        for tier in range(2)
    }
    first = sample_tags(tiers, 4, random.Random(41))
    second = sample_tags(tiers, 4, random.Random(41))
    assert first == second
    assert all(len(values) == 2 for values in first.values())
