# Hasse Curriculum Learning

Minimal reproduction code for the MovieLens experiments in
*Hasse-Anchored Curriculum for Pairwise Preference Learning*.

## Layout

```text
configs/   experiment definitions
hasse/     data construction, selection, training, and evaluation code
tests/     unit tests and archived MovieLens evaluation metrics
data/      generated datasets (ignored)
runs/      checkpoints and per-run metrics (ignored)
```

The six experiments cover these comparisons.

| Name | Comparison |
| --- | --- |
| `scratch` | Ext, Rnd, and Hasse from pretrained initialization |
| `warmup` | Rnd followed by Hasse, Rnd, or Ext |
| `base` | Four Ext/Rnd/Hasse curriculum orderings |
| `aux` | Aux-only continuation after Ext-Rnd |
| `anchor` | Hasse versus matched control anchors |
| `full` | Hasse-only and Hasse+Aux continuation |

## Setup

The release was tested with Python 3.10 and the versions pinned in
`requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

## Build the shared data

Download and extract MovieLens 25M. From the repository root, build the four
paper data seeds as follows.

```bash
python -m hasse.data --source path/to/ml-25m --seeds 41,42,43,44
```

Each seed produces only four files:

```text
data/movie/d41/
├── items.jsonl
├── train.jsonl
├── test.jsonl
└── meta.json
```

`train.jsonl` is the complete training comparison graph. Ext, Rnd, Hasse,
Aux, and control anchors are selected from it at experiment preparation time
instead of being stored as many long, experiment-specific filenames.

## Run one condition

After building a data seed, run one matched experiment cell.

```bash
python -m hasse.run base ext-rnd-hasse \
  --data-seed 41 --train-seed 41 \
  --device cuda:0
```

Outputs are written to `runs/<experiment>/<condition>/d<data-seed>/t<train-seed>/`.
Add `--save-model` only when the final checkpoint itself is needed.

The pretrained model is pinned in `configs/common.yaml`. Use
`--local-files-only` when the corresponding checkpoint is already available
in the local Hugging Face cache.

## Reproduce the reported runs

The default mode follows the original training order. For example, the
following command runs Ext → Rnd, then Unc and Mis, and saves only Mis.

```bash
python -m hasse.run aux aux-mis --data-seed 41 --train-seed 41 --device cuda:0
python -m hasse.verify --experiment aux --condition aux-mis --data-seed 41 --train-seed 41
```

Use `--group` to train and save all conditions in that group in one pass.
In group mode `--out` specifies a runs root. For a single condition it
specifies the individual output directory.

### Historical branch behavior

The original multi-condition runs restored the warm model, learning-rate
schedule and reported step before each final stage. The AdamW state tensors
were shared across branches. Consequently **both the moment estimates and
the AdamW update counters carry over from earlier conditions in the same
group**. The code reproduces this order dependence explicitly. The first
branch update uses a learning rate of zero after scheduler construction.

| Group | Execution order | Dropout RNG between branches |
|---|---|---|
| Aux only | Unc → Mis → Rnd → Ext | Continues |
| Hasse + Aux | Unc → Mis → Rnd → Ext | Continues |
| Each of the four control anchors + Aux | Unc → Mis → Rnd → Ext | Continues |
| Hasse only | One pass → matched updates | Restored to the warm state |

Each group starts independently. The `groups` entries in the YAML files
record the execution order. For a separate comparison from a fresh warm
optimizer, pass `--independent` with a separate `--out` directory. These
results can differ from the published runs.

Scratch uses the global PyTorch RNG after model initialization for data
shuffling. All other stages use a dedicated generator seeded with
`train_seed + 1000 * stage_index` (one-based).

When excluding earlier stages and all four Aux sets leaves fewer than 900
pairs for a movie, NonHasseSmallGap samples from all gap-2 and gap-3 pairs
to match the budget. Across 16 seed combinations, the mean share of anchor
pairs also in Aux was 3.20% for Unc, 3.32% for Mis, 1.68% for Rnd, and 0% for Ext.
No other anchor shared a pair with any Aux set in any of the 16 seed combinations.

### Run and check the grid

For a single seed combination on four GPUs, run the following commands.

```bash
python -m hasse.grid --devices cuda:0 cuda:1 cuda:2 cuda:3 \
  --data-seeds 41 --train-seeds 41 --out runs/paper
python -m hasse.verify runs/paper --data-seed 41 --train-seed 41
```

Omit the seed flags on both commands for all 16 combinations. Use
`--dry-run` to list the grid jobs, or `--experiments scratch base` to
restrict training. The grid skips existing directories containing both
`run.json` and `metrics.json`. Use a new output root for a clean run.
Run `python -m hasse.verify runs/paper --available` to check completed
results while reporting how many evaluation points were skipped.

The verifier reads `tests/endpoints.csv` separately from training. It checks
the step and all six metrics exactly against the archived evaluations.
The 576 final evaluations plus 48 full Scratch evaluations at step 100 give
624 rows. At step 100 the paper table uses `early_end` (90,000 pairs).
The `step` row uses the 10,000-pair trajectory subset. Warmup Rnd → Ext
also records the training-graph gradient factors at the switch.

The reference environment uses Linux, Python 3.10, PyTorch 2.4.0 with CUDA
12.1, and NVIDIA RTX A6000 GPUs. Exact floating-point results may vary on
other hardware or software versions. Run metadata includes the stage sizes,
ordered pair hashes, executed branch order, optimizer counter at the switch
and scheduler plan. Generated data, checkpoints and run outputs are ignored
by Git.
