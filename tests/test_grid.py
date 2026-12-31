import sys
from pathlib import Path

from hasse import grid
from hasse.config import EXPERIMENTS, load_config


def test_grid_partitions_conditions():
    tasks = grid.jobs(EXPERIMENTS, [41], [42])
    expected = {(exp, c["name"]) for exp in EXPERIMENTS for c in load_config(exp)["conditions"]}
    actual = [(exp, name) for exp, group, d, t in tasks for name in group]
    assert len(tasks) == 17
    assert len(actual) == len(set(actual)) == 36
    assert set(actual) == expected


def test_printed_grid_command_is_relative(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    grid.show_command([
        sys.executable, "-m", "hasse.run", "base", "ext-rnd-hasse",
        "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "runs"),
    ])
    assert capsys.readouterr().out.strip() == (
        "python -m hasse.run base ext-rnd-hasse --data-dir data --out runs"
    )


def test_group_and_partial_resume(monkeypatch, tmp_path):
    (tmp_path / "d41").mkdir()
    out = tmp_path / "results"
    calls = []

    def execute(cmd, check):
        assert check
        calls.append(cmd)

    monkeypatch.setattr(grid.subprocess, "run", execute)
    monkeypatch.setattr(sys, "argv", [
        "hasse.grid", "--experiments", "aux", "--data-seeds", "41", "--train-seeds", "42",
        "--data-root", str(tmp_path), "--out", str(out),
    ])
    grid.main()
    cmd, = calls
    assert "--group" in cmd
    assert Path(cmd[cmd.index("--out") + 1]) == out
    path = out / "aux/aux-unc/d41/t42"
    path.mkdir(parents=True)
    for name in ("run.json", "metrics.json"):
        (path / name).write_text("{}")
    calls.clear()
    grid.main()
    assert [cmd[4] for cmd in calls] == ["aux-mis", "aux-rnd", "aux-ext"]
    assert all("--group" not in cmd for cmd in calls)
