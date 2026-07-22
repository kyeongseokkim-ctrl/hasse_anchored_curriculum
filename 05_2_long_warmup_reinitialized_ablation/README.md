# Experiment 5.2: Longer Warm-Up Reinitialized Ablation

## Goal

Test whether the advantage of uncertain auxiliary pairs appears after a longer
random warm-up.

This is an extension of `05_1_short_warmup_reinitialized_ablation`. The first two epochs are fixed across all
conditions:

```text
Phase 1: Random, 1 epoch
Phase 2: Random, 1 epoch
```

After this shared `Rnd -> Rnd` warm-start, the final epoch uses the same
condition set as `05_1_short_warmup_reinitialized_ablation`:

```text
Rnd -> Rnd -> Hasse + Unc
Rnd -> Rnd -> Hasse + Mis
Rnd -> Rnd -> Hasse + Rnd
Rnd -> Rnd -> Hasse + Ext
Rnd -> Rnd -> Rnd
```

The final `Rnd` baseline is matched to the per-context size of `Hasse + Aux`.

## Hypothesis

Unc may become more useful than Rnd only after the model has already completed
enough coarse random learning. Under this view, uncertainty is a late-stage
refinement signal rather than an early-stage exploration signal.

Expected observations:

```text
Mis remains weak or unstable after a longer warm-up.
Unc may close the gap to, or outperform, Rnd in the final epoch.
Hasse+Aux can be compared against same-budget Rnd->Rnd->Rnd.
```

## Data Construction

For each data seed:

1. Build the shared MovieLens pair dataset.
2. Build two independent Random pair sets, each matched per movie to the Hasse
   budget.
3. Train `Rnd -> Rnd` for two epochs total.
4. Score non-Hasse candidate pairs with the two-random-epoch warm-start model.
5. Build matched `Mis`, `Unc`, `Rnd`, and `Ext` auxiliary sets.
6. Build a same-budget final Random baseline matched to `Hasse + Aux`.

## Conditions

```text
unc      = Rnd -> Rnd -> Hasse + Unc
mis      = Rnd -> Rnd -> Hasse + Mis
rnd      = Rnd -> Rnd -> Hasse + Rnd
ext      = Rnd -> Rnd -> Hasse + Ext
rnd_rnd  = Rnd -> Rnd -> Rnd
```

All main experiments are unweighted. The only difference in the final epoch is
which pair file is used.

## Recommended Seed Grid

```text
data seeds:  41, 42, 43, 44
train seeds: 41, 42, 43, 44
total: 16 matched runs per condition
```

## Metrics

Report final held-out metrics after the third epoch:

- Full pair accuracy
- Gap1 accuracy
- Spearman
- Kendall
- NDCG@10
- NDCG@20

Also report auxiliary construction diagnostics:

- `#Mis`
- `#Unc`
- matched `n`
- Hasse size
- final Hasse+Aux size
- same-budget final Random size
- final Random overlap with phase-1/phase-2 Random

## Files

Implemented scripts:

```text
scripts/build_aux_long_base_dataset.py
scripts/build_aux_long_pairs.py
scripts/train_aux_long.py
scripts/analyze_aux_long.py
scripts/run_aux_long_grid.py
```

Expected outputs:

```text
analysis_outputs/aux_long_summary.md
analysis_outputs/aux_long_results.csv
analysis_outputs/aux_long_paired_tests.csv
analysis_outputs/aux_long_budget_diagnostics.csv
```

## Example Commands

Prepare datasets only:

```bash
cd /path/to/Hasse_experiments/05_2_long_warmup_reinitialized_ablation
python3 scripts/run_aux_long_grid.py \
  --prepare-only \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only
```

Run a single smoke test:

```bash
cd /path/to/Hasse_experiments/05_2_long_warmup_reinitialized_ablation
python3 scripts/run_aux_long_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```

Run the full matched grid:

```bash
cd /path/to/Hasse_experiments/05_2_long_warmup_reinitialized_ablation
python3 scripts/run_aux_long_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```

Run only the added Ext condition on top of existing outputs:

```bash
cd /path/to/Hasse_experiments/05_2_long_warmup_reinitialized_ablation
python3 scripts/run_aux_long_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --conditions ext \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```
