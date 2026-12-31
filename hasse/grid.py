"""Run the MovieLens grid with one sequential worker per GPU."""

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from queue import Empty, Queue

from .config import EXPERIMENTS, ROOT, load_config


def jobs(experiments, data_seeds, train_seeds):
    # Keep dependent branches in one process. Schedule longer groups first.
    tasks = []
    for exp in experiments:
        config = load_config(exp)
        groups = [group["order"] for group in config.get("groups", [])]
        if not groups:
            groups = [[cond["name"]] for cond in config["conditions"]]
        for names, d, t in product(groups, data_seeds, train_seeds):
            tasks.append((exp, names, d, t))
    return sorted(tasks, key=lambda task: -len(task[1]))


def show_command(cmd):
    """Print a portable command without exposing the virtualenv location."""
    display = ["python", *cmd[1:]]
    for flag in ("--data-dir", "--out"):
        i = display.index(flag) + 1
        display[i] = os.path.relpath(display[i])
    print(shlex.join(display), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=EXPERIMENTS)
    for kind in ("data", "train"):
        seeds = load_config("base")["seeds"][kind]
        parser.add_argument(f"--{kind}-seeds", type=int, nargs="+", choices=seeds, default=seeds)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "movie")
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for values in (args.devices, args.experiments, args.data_seeds, args.train_seeds):
        if len(values) != len(set(values)):
            parser.error(f"Duplicate arguments in {values}")

    queue = Queue()
    for exp, names, d, t in jobs(args.experiments, args.data_seeds, args.train_seeds):
        paths = [args.out / exp / name / f"d{d}" / f"t{t}" for name in names]
        pending = []
        for name, path in zip(names, paths):
            if (path / "run.json").is_file() and (path / "metrics.json").is_file():
                continue
            if path.exists() and any(path.iterdir()):
                parser.error(f"Incomplete output at {path}. Use a new --out directory.")
            pending.append((name, path))
        if not pending:
            continue
        data = args.data_root / f"d{d}"
        if not args.dry_run and not data.is_dir():
            parser.error(f"Missing dataset {data}")
        # Partial groups are resumed by replaying predecessors without overwriting them.
        grouped = len(names) > 1 and len(pending) == len(names)
        for condition, path in pending[:1] if grouped else pending:
            cmd = [
                sys.executable, "-m", "hasse.run", exp, condition,
                "--data-seed", str(d), "--train-seed", str(t),
                "--data-dir", str(data), "--no-progress",
                "--out", str(args.out if grouped else path),
            ]
            if grouped:
                cmd.append("--group")
            if args.local_files_only:
                cmd.append("--local-files-only")
            queue.put(cmd)

    def worker(device):
        while True:
            try:
                cmd = queue.get_nowait()
            except Empty:
                return
            cmd += ["--device", device]
            show_command(cmd)
            subprocess.run(cmd, check=True)

    print(f"Pending jobs: {queue.qsize()}", flush=True)
    if args.dry_run:
        for index in range(queue.qsize()):
            device = args.devices[index % len(args.devices)]
            show_command(queue.get_nowait() + ["--device", device])
        return
    with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        list(pool.map(worker, args.devices))


if __name__ == "__main__":
    main()
