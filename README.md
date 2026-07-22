# Hasse-Anchored Curriculum Experiments

This directory is the release-oriented experiment package for the paper. The
main folders are numbered to match the experiment order in the manuscript.

The package includes the scripts needed to rebuild each experiment, the
analysis CSV/Markdown outputs used for the paper tables, and the plot artifacts
used for the paper figures. Large machine-specific artifacts such as generated
datasets, training runs, checkpoints, and Python caches are ignored by
`.gitignore` and should be omitted from release archives unless generated
artifacts are intentionally bundled.

The MovieLens 25M source files are not redistributed in this package. Download
MovieLens 25M separately and pass its directory with `--ml25m-dir`; the expected
files are `movies.csv`, `genome-tags.csv`, and `genome-scores.csv`.

## Paper Experiment Mapping

| Paper section | Folder |
| --- | --- |
| Experiment 1.1: Hasse from Scratch | `01_1_hasse_from_scratch` |
| Experiment 1.2: Hasse after Warm-Up | `01_2_hasse_after_warmup` |
| Experiment 2: Base Curriculum Ordering | `02_base_curriculum_ordering` |
| Experiment 3.1: Aux-Only Continuation | `03_1_aux_only_continuation` |
| Experiment 3.2: Hasse versus Other Anchors | `03_2_anchors` |
| Experiment 4: Full Curriculum with Hasse+Aux | `04_full_curriculum_with_hasse_aux` |
| Experiment 5.1: Short Warm-Up Reinitialized Ablation | `05_1_short_warmup_reinitialized_ablation` |
| Experiment 5.2: Longer Warm-Up Reinitialized Ablation | `05_2_long_warmup_reinitialized_ablation` |

Shared training and plotting utilities live in `common/`. Paper figures live in
`figures/`, with folder names matching the experiment folders above.

## Plot Scripts

Experiment-specific plot scripts:

- `01_1_hasse_from_scratch/scripts/plot_no_curriculum.py`
- `01_2_hasse_after_warmup/scripts/plot_anchor.py`
- `03_1_aux_only_continuation/scripts/plot_no_anchor.py`
- `03_2_anchors/scripts/plot_anchor_test.py`

Shared plot helpers:

- `common/plot_step_trajectories.py`
- `common/combine_step_figures.py`

The remaining figure folders are generated from analysis outputs using these
shared helpers or from the included analysis CSV files.

## Basic Usage

Install the base dependencies:

```bash
pip install -r requirements.txt
```

For LoRA experiments:

```bash
pip install -r requirements-lora.txt
```

Each experiment folder contains a local `README.md` and scripts. Most scripts
expect the MovieLens 25M directory to be supplied with `--ml25m-dir`.

For a small sanity check, run one seed pair before launching the full grid:

```bash
cd 01_1_hasse_from_scratch
python3 scripts/run_no_curriculum_grid.py \
  --data-seeds 41 \
  --train-seeds 41 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

## Large Artifacts

The following machine-specific or large generated artifacts are intentionally
ignored by version control and should normally be omitted from release archives:

- `datasets/`
- `runs/`
- `aux_pairs/`
- `.cache/`, `logs/`, and `wandb/`
- model checkpoints and optimizer states
- Python cache directories

Run the corresponding experiment scripts to regenerate those artifacts locally.

## Reproducibility Notes

The included analysis CSV files contain the numeric outputs used to produce the
paper tables and figures. Path-like columns in those CSV files are descriptive
only; they may use placeholders such as `<LOCAL_EXPERIMENT_ROOT>` rather than
machine-specific absolute paths.

The base requirements are intentionally lightweight. For exact reproduction,
record the Python, CUDA, PyTorch, and Transformers versions used in your local
environment alongside any newly generated results.

## Citation

Please cite the accompanying paper if you use this code or the released
experimental outputs. A machine-readable citation template is provided in
`CITATION.cff`.
