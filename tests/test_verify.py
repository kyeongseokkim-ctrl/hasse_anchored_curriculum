import csv
import json
from collections import Counter

import pytest

from hasse import verify


def test_reference_covers_all_conditions():
    with verify.REFERENCE.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 624
    keys = [(r["experiment"], r["condition"], r["data_seed"], r["train_seed"]) for r in rows]
    assert len(set(keys)) == 576
    assert all(n == (2 if key[0] == "scratch" else 1) for key, n in Counter(keys).items())


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    reference = tmp_path / "reference.csv"
    monkeypatch.setattr(verify, "REFERENCE", reference)
    common = dict(experiment="scratch", condition="ext", data_seed=41, train_seed=42)
    early = dict(common, global_step=100, **dict.fromkeys(verify.METRICS, 0.5))
    final = dict(common, global_step=1407, **dict.fromkeys(verify.METRICS, 0.75))
    with reference.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(early))
        writer.writeheader()
        writer.writerows([early, final, dict(final, train_seed=43, experiment="base")])
    path = tmp_path / "scratch/ext/d41/t42/metrics.json"
    path.parent.mkdir(parents=True)
    history = [
        dict(early, event="step", pair_acc_full=0.4),
        dict(early, event="early_end"),
        dict(final, event="stage_end"),
    ]
    return path, history


def test_filters_and_missing_runs(tmp_path, scratch, capsys):
    path, history = scratch
    assert verify.main([str(tmp_path), "--available"]) == 1
    path.write_text(json.dumps(history))
    assert verify.main([str(tmp_path)]) == 1
    assert verify.main([str(tmp_path), "--available"]) == 0
    assert "exact=2 different=0 missing=0 skipped=1" in capsys.readouterr().out
    filters = ["--experiment", "scratch", "--condition", "ext", "--data-seed", "41"]
    assert verify.main([str(tmp_path), *filters, "--train-seed", "42"]) == 0
    assert verify.main([str(tmp_path), "--condition", "unknown"]) == 1


@pytest.mark.parametrize(
    "field, value",
    [
        ("pair_acc_full", 0.7500000000000001),
        ("data_seed", 44),
        ("global_step", 1406),
        ("condition", "rnd"),
    ],
)
def test_rejects_wrong_endpoint(tmp_path, scratch, capsys, field, value):
    path, history = scratch
    history.append(dict(history[-1], **{field: value}))
    path.write_text(json.dumps(history))
    assert verify.main([str(tmp_path), "--available"]) == 1
    output = capsys.readouterr().out
    assert field in output and "exact=1 different=1" in output


def test_available_rejects_partial_or_invalid_history(tmp_path, scratch):
    path, history = scratch
    for invalid in [history[:2], history[::2], history + [history[1]], [], {}, [None]]:
        path.write_text(json.dumps(invalid))
        assert verify.main([str(tmp_path), "--available"]) == 1
    path.write_text("[")
    assert verify.main([str(tmp_path), "--available"]) == 1
