# Hasse Curriculum Learning

Minimal reproduction code for the MovieLens experiments in
*Hasse-Anchored Curriculum for Pairwise Preference Learning*.

## Layout

```text
configs/   experiment definitions
hasse/     data construction, selection, training, and evaluation code
tests/     fast checks that do not require model training
data/      generated datasets (ignored)
runs/      checkpoints and per-run metrics (ignored)
```

The six experiment names follow the manuscript:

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
paper data seeds with:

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

After building a data seed, run one matched experiment cell with:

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

Each YAML file in `configs/` lists the condition names for that experiment.
Run the desired conditions over data seeds 41--44 and training seeds 41--44
to reproduce the matched evaluation grid.

## Reproducibility

Pair selection, data-loader shuffling, and model initialization are seeded.
Each run records its resolved configuration, stage sizes, ordered-selection
hashes, learning-rate schedule, intermediate evaluations, and final metrics.
Generated data, model checkpoints, and run outputs are excluded from version
control.
