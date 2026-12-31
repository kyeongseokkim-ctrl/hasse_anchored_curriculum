"""Run a paper condition or its original group for one matched seed cell."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping

import torch

from .config import EXPERIMENTS, ROOT, display_path, load_config
from .data import ITEMS_FILE, TEST_FILE, TRAIN_FILE, read_jsonl
from .eval import evaluate, score_items, score_pairs, switch_metrics
from .model import load_model, save_model
from .select import (
    Pair,
    Selection,
    counts,
    gap_counts,
    hasse,
    non_hasse,
    pair_key,
    repeat_to_budget,
    resolve_budget,
    select_aux,
    select_ext,
    select_random,
    select_smallgap,
)
from .train import (
    Stage,
    count_updates,
    item_texts,
    learning_rate,
    make_state,
    set_seed,
    train_stage,
)


def pair_digest(rows: list[Pair]) -> str:
    """Hash the selected pair identities in presentation order."""

    digest = hashlib.sha256()
    for row in rows:
        digest.update("\t".join(pair_key(row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("condition")
    parser.add_argument("--data-seed", type=int, required=True)
    parser.add_argument("--train-seed", type=int, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--group", action="store_true",
        help="Run and save the entire original group. --out is a runs root.",
    )
    modes.add_argument(
        "--independent", action="store_true",
        help="Skip predecessor branches for an independent comparison.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def find_condition(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    matches = [condition for condition in config["conditions"] if condition["name"] == name]
    if not matches:
        choices = ", ".join(condition["name"] for condition in config["conditions"])
        raise ValueError(f"Unknown condition {name!r}; choose from {choices}")
    return matches[0]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def needs_scores(stage: Mapping[str, Any]) -> bool:
    parts = stage.get("parts", [stage])
    return any(
        str(part["data"]).startswith("aux-") or part["budget"] in {"aux", "final"}
        for part in parts
    )


class PairBuilder:
    """Resolve concise stage specs into the exact paper pair selections."""

    def __init__(
        self,
        experiment: str,
        config: Mapping[str, Any],
        source: list[Pair],
        *,
        data_seed: int,
        train_seed: int,
    ):
        self.experiment = experiment
        self.config = config
        self.source = source
        self.data_seed = data_seed
        self.train_seed = train_seed
        self.scored: list[Pair] | None = None
        self.aux: dict[str, Selection] | None = None
        self.catalog = self._base_catalog()

    def budget(self, name: str) -> dict[str, int]:
        return resolve_budget(
            name,
            self.config["budgets"],
            self.source,
            scored_rows=self.scored,
        )

    def _base_catalog(self) -> dict[tuple[str, str], Selection]:
        start = resolve_budget("start", self.config["budgets"], self.source)
        middle = resolve_budget("middle", self.config["budgets"], self.source)
        end = resolve_budget("end", self.config["budgets"], self.source)

        ext = select_ext(self.source, start, self.data_seed)
        rnd_start = select_random(
            self.source,
            start,
            self.data_seed + 101,
            exclude=ext.rows,
        )
        early = [*ext.rows, *rnd_start.rows]
        rnd_middle = select_random(
            self.source,
            middle,
            self.data_seed + 202,
            exclude=early,
        )
        rnd_end = select_random(
            self.source,
            end,
            self.data_seed + 303,
            exclude=[*early, *rnd_middle.rows],
        )
        return {
            ("ext", "start"): ext,
            ("rnd", "start"): rnd_start,
            ("rnd", "middle"): rnd_middle,
            ("rnd", "end"): rnd_end,
        }

    def attach_scores(self, scored: list[Pair]) -> None:
        self.scored = scored
        aux_budget = self.budget("aux")
        self.aux = select_aux(scored, aux_budget, self.train_seed)

    def _hasse(self, budget: dict[str, int]) -> Selection:
        rows = hasse(self.source)
        if counts(rows) != budget:
            raise ValueError("Hasse stage budget does not match the complete cover set")
        return Selection(rows, budget, gap_counts(rows))

    def _part(
        self,
        part: Mapping[str, Any],
        *,
        stage_index: int,
        used: list[Pair],
    ) -> Selection:
        data = str(part["data"])
        budget_name = str(part["budget"])
        budget = self.budget(budget_name)

        if data == "hasse":
            if part.get("sampling") == "repeat":
                cover = hasse(self.source)
                extra = repeat_to_budget(
                    cover,
                    self.budget("aux"),
                    self.train_seed + 300000,
                )
                rows = [*cover, *extra.rows]
                if counts(rows) != budget:
                    raise ValueError("Repeated Hasse rows do not match the final budget")
                return Selection(rows, budget, gap_counts(rows))
            return self._hasse(budget)

        if data.startswith("aux-"):
            if self.aux is None:
                raise ValueError("Aux selection requires checkpoint-scored pairs")
            return self.aux[data.removeprefix("aux-")]

        if data == "ext":
            return select_ext(self.source, budget, self.data_seed)

        if self.experiment == "base" and data == "rnd":
            return self.catalog[(data, budget_name)]

        if self.experiment in {"aux", "anchor", "full"} and stage_index <= 2:
            if data == "rnd" and budget_name == "middle":
                return self.catalog[(data, budget_name)]

        if self.experiment == "scratch" and data == "rnd":
            return select_random(self.source, budget, self.data_seed)

        if self.experiment == "warmup" and data == "rnd":
            seed = self.data_seed if stage_index == 1 else self.data_seed + 100000
            exclude = () if stage_index == 1 else used
            return select_random(self.source, budget, seed, exclude=exclude)

        if self.experiment == "anchor":
            if self.aux is None:
                raise ValueError("Anchor selection requires all matched Aux sets")
            all_aux = [row for selection in self.aux.values() for row in selection.rows]
            excluded = [*used, *all_aux]
            smallgap = self.config["selectors"]["smallgap"]
            if data == "rnd":
                return select_random(
                    self.source,
                    budget,
                    self.train_seed + 200000,
                    exclude=excluded,
                )
            if data == "nonhasse-rnd":
                return select_random(
                    non_hasse(self.source),
                    budget,
                    self.train_seed + 200000,
                    exclude=excluded,
                )
            if data == "smallgap":
                return select_smallgap(
                    self.source,
                    budget,
                    self.train_seed + 300000,
                    min_gap=int(smallgap["min_gap"]),
                    max_gap=int(smallgap["max_gap"]),
                    exclude=excluded,
                )
            if data == "nonhasse-smallgap":
                return select_smallgap(
                    non_hasse(self.source),
                    budget,
                    self.train_seed + 300000,
                    min_gap=int(smallgap["min_gap"]),
                    max_gap=int(smallgap["max_gap"]),
                    exclude=excluded,
                )

        raise ValueError(f"Unsupported selector {data!r} in {self.experiment} stage {stage_index}")

    def stage(
        self,
        definition: Mapping[str, Any],
        *,
        stage_index: int,
        used: list[Pair],
    ) -> tuple[Stage, dict[str, Any]]:
        parts = definition.get("parts", [definition])
        selections = [self._part(part, stage_index=stage_index, used=used) for part in parts]
        rows = [row for selection in selections for row in selection.rows]
        name = "+".join(str(part["data"]) for part in parts)
        audit = {
            "index": stage_index,
            "name": name,
            "pairs": len(rows),
            "gaps": gap_counts(rows),
            "parts": [
                {
                    "data": part["data"],
                    "budget": part["budget"],
                    "pairs": len(selection.rows),
                    "gaps": selection.gaps,
                    "fallback_movies": list(selection.fallback_movies),
                }
                for part, selection in zip(parts, selections)
            ],
        }
        return Stage(name, rows), audit


def evaluation_row(
    metrics: Mapping[str, float | int],
    *,
    experiment: str,
    condition: str,
    data_seed: int,
    train_seed: int,
    stage: str,
    stage_index: int,
    stage_step: int,
    global_step: int,
    event: str,
    pairs: int | None,
    loss: float | None,
    lr: float,
) -> dict[str, Any]:
    return {
        "experiment": experiment,
        "condition": condition,
        "data_seed": data_seed,
        "train_seed": train_seed,
        "stage": stage,
        "stage_index": stage_index,
        "stage_step": stage_step,
        "global_step": global_step,
        "event": event,
        "train_pairs": pairs,
        "train_loss": loss,
        "learning_rate": lr,
        **metrics,
    }


def branch_order(
    config: Mapping[str, Any], name: str, *, entire: bool = False, independent: bool = False
) -> tuple[list[str], bool]:
    """Return the historical order through the requested condition."""
    for group in config.get("groups", []):
        names = group["order"]
        if name in names:
            if independent:
                return [name], False
            stop = len(names) if entire else names.index(name) + 1
            return names[:stop], group.get("reset_rng", False)
    if entire or independent:
        raise ValueError("--group and --independent require a branched experiment")
    return [name], False


def run(args: argparse.Namespace) -> Path:
    config = load_config(args.experiment)
    condition = find_condition(config, args.condition)
    if args.data_seed not in config["seeds"]["data"]:
        raise ValueError(f"Data seed {args.data_seed} is outside the paper grid")
    if args.train_seed not in config["seeds"]["train"]:
        raise ValueError(f"Training seed {args.train_seed} is outside the paper grid")

    branched = bool(config.get("groups"))
    order, reset_rng = branch_order(
        config, args.condition, entire=args.group, independent=args.independent
    )
    data_dir = args.data_dir or ROOT / "data" / "movie" / f"d{args.data_seed}"
    outputs = {}
    for name in order if args.group else [args.condition]:
        root = args.out if args.group and args.out else ROOT / "runs"
        path = root / args.experiment / name / f"d{args.data_seed}" / f"t{args.train_seed}"
        if not args.group and args.out:
            path = args.out
        if path.exists() and any(path.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output is not empty: {path}")
        outputs[name] = path

    items = read_jsonl(data_dir / ITEMS_FILE)
    texts = item_texts(items)
    source = read_jsonl(data_dir / TRAIN_FILE)
    test_pairs = read_jsonl(data_dir / TEST_FILE)
    stage_definitions = list(config.get("prefix", []))
    if not branched:
        stage_definitions.extend(condition["stages"])
    builder = PairBuilder(
        args.experiment,
        config,
        source,
        data_seed=args.data_seed,
        train_seed=args.train_seed,
    )

    stages: list[Stage] = []
    audits: list[dict[str, Any]] = []
    used: list[Pair] = []
    for index, definition in enumerate(stage_definitions, start=1):
        stage, audit = builder.stage(definition, stage_index=index, used=used)
        stages.append(stage)
        audits.append(audit)
        used.extend(stage.pairs)

    train_options = config["train"]
    schedule = config.get("schedule")
    if schedule:
        planned_updates = int(schedule["planned_updates"])
        warmup_updates = int(schedule["warmup_updates"])
    else:
        planned_updates = count_updates(
            stages,
            int(train_options["batch_size"]),
            int(train_options["epochs_per_stage"]),
        )
        warmup_updates = int(planned_updates * float(train_options["warmup_ratio"]))

    set_seed(args.train_seed)
    model_options = config["model"]
    model, tokenizer = load_model(
        model_options["name"],
        revision=model_options.get("revision"),
        local_files_only=args.local_files_only,
    )
    device = resolve_device(args.device)
    model.to(device)
    plan = dict(
        learning_rate=float(train_options["learning_rate"]),
        weight_decay=float(train_options["weight_decay"]),
        planned_updates=planned_updates,
        warmup_updates=warmup_updates,
    )

    state = make_state(model, **plan)
    eval_options = config["eval"]
    intermediate_count = min(int(eval_options["intermediate_pairs"]), len(test_pairs))
    intermediate_pairs = random.Random(args.train_seed + 2).sample(
        test_pairs,
        intermediate_count,
    )
    progress = not args.no_progress
    history: list[dict[str, Any]] = []
    current = order[0]
    optimizer_start_step = None
    stage_results: list[dict[str, Any]] = []

    def training_scores():
        train_ids = {str(row["movie_id"]) for row in source}
        train_items = [row for row in items if str(row["movie_id"]) in train_ids]
        return score_items(
            model, tokenizer, train_items, device,
            batch_size=int(train_options["score_batch_size"]),
            max_length=int(model_options["max_length"]), progress=progress,
        )

    def record(
        pairs: list[Pair],
        *,
        stage: str,
        stage_index: int,
        stage_step: int,
        event: str,
        train_pairs: int | None,
        loss: float | None,
        ranking: bool,
    ) -> None:
        metrics = evaluate(
            model,
            tokenizer,
            items,
            pairs,
            device,
            batch_size=int(train_options["eval_batch_size"]),
            max_length=int(model_options["max_length"]),
            ranking=ranking,
            progress=progress,
        )
        if current == "rnd-ext" and stage_index == 1 and event == "stage_end":
            metrics.update(switch_metrics(source, training_scores()))
        row = evaluation_row(
            metrics,
            experiment=args.experiment,
            condition=current,
            data_seed=args.data_seed,
            train_seed=args.train_seed,
            stage=stage,
            stage_index=stage_index,
            stage_step=stage_step,
            global_step=state.global_step,
            event=event,
            pairs=train_pairs,
            loss=loss,
            lr=learning_rate(state),
        )
        history.append(row)
        print(json.dumps(row), flush=True)

    record(
        test_pairs,
        stage="initial",
        stage_index=0,
        stage_step=0,
        event="initial",
        train_pairs=None,
        loss=None,
        ranking=True,
    )

    def fit(stage: Stage, index: int) -> None:
        if index > 1:
            record(
                test_pairs, stage=stage.name, stage_index=index, stage_step=0,
                event="stage_start", train_pairs=len(stage.pairs), loss=None, ranking=True,
            )
        every = int(eval_options["every_steps"])
        early_every = int(eval_options.get("early_every_steps", 0))
        early_until = int(eval_options.get("early_until_step", 0))

        def on_step(global_step: int, local_step: int, recent_loss: float, mean_loss: float) -> None:
            regular = every > 0 and global_step % every == 0
            early = (
                early_every > 0
                and global_step <= early_until
                and global_step % early_every == 0
            )
            if regular or early:
                record(
                    intermediate_pairs,
                    stage=stage.name,
                    stage_index=index,
                    stage_step=local_step,
                    event="step",
                    train_pairs=len(stage.pairs),
                    loss=recent_loss,
                    ranking=False,
                )
            if early_until > 0 and global_step == early_until:
                record(
                    test_pairs,
                    stage=stage.name,
                    stage_index=index,
                    stage_step=local_step,
                    event="early_end",
                    train_pairs=len(stage.pairs),
                    loss=mean_loss,
                    ranking=True,
                )

        result = train_stage(
            model,
            tokenizer,
            stage,
            texts,
            state,
            device,
            stage_index=index,
            train_seed=args.train_seed,
            batch_size=int(train_options["batch_size"]),
            max_length=int(model_options["max_length"]),
            passes=int(train_options["epochs_per_stage"]),
            gradient_clip=float(train_options["gradient_clip"]),
            progress=progress,
            global_shuffle=args.experiment == "scratch",
            on_step=on_step,
        )
        record(
            test_pairs,
            stage=stage.name,
            stage_index=index,
            stage_step=result.steps,
            event="stage_end",
            train_pairs=result.pairs,
            loss=result.mean_loss,
            ranking=True,
        )
        stage_results.append(
            {
                "name": result.name,
                "pairs": result.pairs,
                "steps": result.steps,
                "mean_loss": result.mean_loss,
                "global_step": result.global_step,
            }
        )

    def write_result(output: Path) -> None:
        output.mkdir(parents=True, exist_ok=True)
        summary = {
            "experiment": args.experiment,
            "condition": current,
            "independent": args.independent,
            "shuffle": "global" if args.experiment == "scratch" else "stage_seed",
            "branch_order": order[:order.index(current) + 1] if branched else [],
            "reset_rng": reset_rng,
            "optimizer_start_step": optimizer_start_step,
            "data_seed": args.data_seed,
            "train_seed": args.train_seed,
            "data_dir": display_path(data_dir),
            "output": display_path(output),
            "device": str(device),
            "model": model_options,
            "train": train_options,
            "planned_updates": planned_updates,
            "warmup_updates": warmup_updates,
            "actual_updates": state.global_step,
            "stages": stage_results,
            "selections": [
                {**audit, "sha256": pair_digest(stage.pairs)}
                for stage, audit in zip(stages, audits)
            ],
        }
        (output / "metrics.json").write_text(
            json.dumps(history, indent=2) + "\n",
            encoding="utf-8",
        )
        (output / "run.json").write_text(
            json.dumps(summary, indent=2) + "\n",
            encoding="utf-8",
        )
        if args.save_model:
            save_model(model, tokenizer, output / "model")

    for index, stage in enumerate(stages, 1):
        fit(stage, index)

    if not branched:
        write_result(outputs[current])
        return outputs[current]

    if any(needs_scores(find_condition(config, name)["stages"][0]) for name in order):
        builder.attach_scores(score_pairs(source, training_scores()))

    # Each original process had one warm snapshot. Model weights, scheduler
    # and reported step rewind. AdamW moments and counters continue in order.
    warm_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    warm_schedule = copy.deepcopy(state.scheduler.state_dict())
    warm_step = state.global_step
    warm_history = history.copy()
    warm_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    index = len(stages) + 1

    for current in order:
        definition = find_condition(config, current)["stages"][0]
        stage, audit = builder.stage(definition, stage_index=index, used=used)
        stages[index - 1:] = [stage]
        audits[index - 1:] = [audit]
        stage_results[index - 1:] = []
        history = [dict(row, condition=current) for row in warm_history]
        model.load_state_dict(warm_weights)
        # Explicitly carry the preceding branch's state, without depending
        # on PyTorch sharing tensor storage between optimizers.
        state = make_state(
            model, **plan, optimizer_state=state.optimizer.state_dict(),
            scheduler_state=warm_schedule, global_step=warm_step,
        )
        optimizer_start_step = int(next(iter(state.optimizer.state.values()))["step"])
        if reset_rng:
            torch.set_rng_state(warm_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        fit(stage, index)
        if current in outputs:
            write_result(outputs[current])
    return outputs[args.condition]


def main() -> None:
    output = run(parse_args())
    print(f"complete: {display_path(output)}", flush=True)


if __name__ == "__main__":
    main()
