# Experiment 2: Base Curriculum Ordering

## Goal

Test whether an easy `Ext` warm-start and a late `Hasse` anchor improve
generalization under a three-stage curriculum.

Main conditions:

```text
Ext -> Rnd -> Hasse
Rnd -> Rnd -> Hasse
Ext -> Rnd -> Rnd
Rnd -> Rnd -> Rnd
```

## Redesign

The previous implementation restarted the optimizer and scheduler at every
phase. This version runs all three phases in one training process:

```text
one model
one optimizer
one linear warmup/decay scheduler
one global_step counter
phase-specific datasets
```

Only the active training pair file changes at the phase boundary. The optimizer
and scheduler state continue across phase boundaries.

## Interpretation

This experiment separates two questions:

```text
Ext effect:
  Ext -> Rnd -> Hasse vs Rnd -> Rnd -> Hasse

Late Hasse effect after Ext:
  Ext -> Rnd -> Hasse vs Ext -> Rnd -> Rnd

Late Hasse effect after Rnd:
  Rnd -> Rnd -> Hasse vs Rnd -> Rnd -> Rnd

Full curriculum:
  Ext -> Rnd -> Hasse vs Rnd -> Rnd -> Rnd
```

The main claim should rely on final metrics and post-switch behavior, not on
monotonic improvement at every step.

## Dataset Construction

For each data seed:

1. Build the base MovieLens ranking dataset.
2. Build `Ext` pairs as large-gap pairs.
3. Build phase-1 random pairs matched to the Ext budget.
4. Build phase-2 random pairs matched to the Hasse budget.
5. Build phase-3 random pairs matched to the Hasse budget.
6. Copy Hasse pairs and the held-out movie test set.

Required pair files:

```text
items.jsonl
pairs_ext_phase1_train.jsonl
pairs_random_phase1_ext_budget_train.jsonl
pairs_random_phase2_hasse_budget_train.jsonl
pairs_hasse_phase3_train.jsonl
pairs_random_phase3_hasse_budget_train.jsonl
pairs_test_heldout_movies_full.jsonl
metadata_curriculum.json
```

## Logging

The trainer records:

```text
initial
phase1_end
phase2_start_before_training
phase2_end
phase3_start_before_training
every N optimizer steps
phase3_end
```

The phase-start rows should match the preceding phase-end row. This makes
switch-time artifacts visible rather than hidden inside connected curves.

## Implemented Scripts

```text
scripts/build_curriculum_dataset.py
scripts/run_curriculum_grid.py
scripts/analyze_curriculum.py
../common/train_continuous_curriculum.py
```

## Example Commands

Smoke test:

```bash
cd /path/to/Hasse_experiments/02_base_curriculum_ordering
python3 scripts/run_curriculum_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

Full matched grid:

```bash
cd /path/to/Hasse_experiments/02_base_curriculum_ordering
python3 scripts/run_curriculum_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

## Outputs

```text
02_base_curriculum_ordering/datasets/
02_base_curriculum_ordering/runs/
02_base_curriculum_ordering/analysis_outputs/
```

Analysis files:

```text
analysis_outputs/curriculum_results.csv
analysis_outputs/curriculum_summary.md
analysis_outputs/curriculum_paired_tests.csv
analysis_outputs/curriculum_phase_trajectory.csv
analysis_outputs/curriculum_step_trajectory.csv
```
