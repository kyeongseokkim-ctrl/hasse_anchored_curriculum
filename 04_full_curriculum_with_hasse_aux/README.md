# Experiment 4: Full Curriculum with Hasse+Aux

## Goal

Test the final-stage auxiliary version of the curriculum:

```text
Ext -> Rnd -> Hasse + Aux
```

This experiment combines the curriculum warm-up from `02_base_curriculum_ordering` with the
branching Hasse+Aux comparison from `05_1_short_warmup_reinitialized_ablation` and `05_2_long_warmup_reinitialized_ablation`.

## Conditions

```text
unc     Ext -> Rnd -> Hasse + Unc
mis     Ext -> Rnd -> Hasse + Mis
rnd     Ext -> Rnd -> Hasse + Rnd
ext     Ext -> Rnd -> Hasse + Ext
rnd_rnd Ext -> Rnd -> Rnd
```

The `rnd_rnd` condition is a same-budget random final-stage baseline. Its final
random set is matched to the per-movie size of `Hasse + Aux`.

## Continuous Design

Each matched run uses one shared warm-up trunk:

```text
phase1: Ext
phase2: Rnd
```

After phase 2, the warm-start model scores non-Hasse candidates. The trainer
then constructs budget-matched `Unc`, `Mis`, `Rnd`, and `Ext` auxiliary sets,
copies the phase-2 model/optimizer/scheduler state, and branches all final
conditions from exactly that same state.

The optimizer and global linear warmup/decay scheduler are continuous across
the phase boundaries. Only the active training pair file changes.

## Example Commands

Smoke test:

```bash
cd <repo>/Hasse_experiments/04_full_curriculum_with_hasse_aux
python3 scripts/run_curriculum_aux_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --warmup-ratio 0.06 \
  --local-files-only \
  --analyze
```

Full matched grid:

```bash
cd <repo>/Hasse_experiments/04_full_curriculum_with_hasse_aux
python3 scripts/run_curriculum_aux_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --warmup-ratio 0.06 \
  --local-files-only \
  --analyze
```

## Outputs

```text
04_full_curriculum_with_hasse_aux/datasets/
04_full_curriculum_with_hasse_aux/runs/
04_full_curriculum_with_hasse_aux/analysis_outputs/
```

Analysis files:

```text
analysis_outputs/curriculum_aux_results.csv
analysis_outputs/curriculum_aux_summary.md
analysis_outputs/curriculum_aux_paired_tests.csv
analysis_outputs/curriculum_aux_budget_diagnostics.csv
analysis_outputs/curriculum_aux_phase_trajectory.csv
analysis_outputs/curriculum_aux_step_trajectory.csv
```
