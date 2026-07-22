# Experiment 1.2: Hasse after Warm-Up

## Goal

Test whether Hasse pairs are useful as a late-stage anchor after a random warm
start, while removing the phase-restart artifact present in the previous
implementation.

Main comparison:

```text
Rnd -> Rnd
Rnd -> Hasse
```

The first phase is identical across conditions. The second phase changes only
the pair selector. Unlike the earlier experiment, both phases must be trained
inside one continuous training process.

## Motivation for Redesign

The old implementation ran each phase as a separate training job. That meant
the model weights were carried over, but the optimizer state, scheduler state,
and local step counter were reset at every phase boundary. This makes switch
time accuracy dips difficult to interpret: a dip may reflect the selector, the
new random subset, or the restarted optimizer schedule.

This redesigned experiment treats the curriculum as one training run:

```text
one model
one optimizer
one scheduler
one global_step counter
phase-specific datasets
```

Only the active training pair file changes at the phase boundary.

## Main Conditions

### Condition A: Rnd -> Rnd

```text
Phase 1: Random pairs, Hasse-matched budget
Phase 2: Random pairs, Hasse-matched budget
```

The phase-2 random set is sampled per movie with the same count as the Hasse
set. It should be disjoint from the phase-1 random set when enough pairs are
available. This remains the same-budget random continuation baseline.

### Condition B: Rnd -> Hasse

```text
Phase 1: Random pairs, Hasse-matched budget
Phase 2: Hasse pairs
```

This tests whether replacing late random training pairs with Hasse pairs
improves final ranking generalization.

## Optional Diagnostic Control

If switch-time dips remain suspicious, add a diagnostic condition:

```text
Rnd -> SameRnd
```

Here phase 2 reuses the same random pair file as phase 1. This is not a main
paper condition, but it separates the effect of a new disjoint random subset
from the effect of the phase boundary itself.

Expected interpretation:

```text
Rnd -> SameRnd has no dip:
  the remaining dip in Rnd -> Rnd comes from changing the random subset.

Rnd -> SameRnd still dips:
  the dip is likely caused by optimization/logging behavior, not data selection.
```

## Dataset Construction

For each data seed:

1. Build the base MovieLens ranking dataset.
2. Build Hasse training pairs.
3. Sample phase-1 random pairs per movie to match the Hasse budget.
4. Sample phase-2 random pairs per movie to match the Hasse budget.
5. Copy the held-out movie full-pair test set.

Required pair files:

```text
items.jsonl
pairs_hasse_train.jsonl
pairs_random_phase1_train.jsonl
pairs_random_phase2_hasse_budget_train.jsonl
pairs_test_heldout_movies_full.jsonl
metadata_anchor.json
```

Metadata must include:

```text
num_hasse_pairs
num_phase1_random_pairs
num_phase2_random_pairs
phase1_random_hasse_count_match
phase2_random_hasse_count_match
phase1_phase2_random_overlap
hasse_gap_counts
phase1_random_gap_counts
phase2_random_gap_counts
```

## Continuous Training Requirements

The trainer for this experiment must satisfy:

```text
Initialize model once.
Initialize optimizer once.
Initialize scheduler once over total planned steps.
Keep optimizer state across phase boundary.
Keep scheduler state across phase boundary.
Keep one monotonic global_step counter.
Change only the active DataLoader at phase boundary.
```

Total scheduler steps:

```text
total_steps =
  steps(phase1_random) * phase1_epochs
  + steps(phase2_pairs) * phase2_epochs
```

Warmup should be computed from this total:

```text
warmup_steps = floor(total_steps * warmup_ratio)
```

Do not restart warmup at phase 2.

## Evaluation and Logging

Use a fixed held-out movie test set for all evaluations within a data seed.

Required evaluation points:

```text
initial
phase1_end
phase2_start_before_training
every N global optimizer steps
phase2_end
```

`phase2_start_before_training` should be equal to `phase1_end` up to evaluation
noise. Keeping this row makes it obvious whether a plotted drop is real or just
an artifact from connecting sparse points.

Each metric row should include:

```text
condition
data_seed
train_seed
global_step
phase
phase_index
phase_local_step
event
train_pairs
num_train_pairs
eval_pairs
full_accuracy
gap1_accuracy
spearman
kendall
ndcg_at_10
ndcg_at_20
train_loss
learning_rate
```

Recommended step evaluation:

```text
--eval-every-steps 100
```

For speed, intermediate evaluations may use a fixed subsample of the test set,
but final phase-end evaluations should use the full held-out test set.

## Primary Metrics

Report final held-out metrics:

- Full pair accuracy
- Gap1 accuracy
- Spearman
- Kendall
- NDCG@10
- NDCG@20

Also report post-switch recovery curves:

- Full pair accuracy vs global optimizer step
- Gap1 accuracy vs global optimizer step

The main claim should rely on final metrics and post-switch recovery, not on
monotonic improvement at every step.

## Seed Grid

Use the matched 4 by 4 grid:

```text
data seeds:  41, 42, 43, 44
train seeds: 41, 42, 43, 44
```

This gives 16 matched runs per condition.

## Expected Outputs

```text
01_2_hasse_after_warmup/
  README.md
  scripts/
  datasets/
  runs/
  analysis_outputs/
```

Analysis outputs:

```text
analysis_outputs/anchor_results.csv
analysis_outputs/anchor_summary.md
analysis_outputs/anchor_paired_tests.csv
analysis_outputs/anchor_phase_trajectory.csv
analysis_outputs/anchor_step_trajectory.csv
```

Figure outputs:

```text
figures/01_2_hasse_after_warmup/
  accuracy_time_full_step.pdf
  accuracy_time_gap1_step.pdf
  accuracy_time_full_postswitch.pdf
  accuracy_time_gap1_postswitch.pdf
```

## Implemented Scripts

```text
scripts/build_anchor_dataset.py
scripts/run_anchor_grid.py
scripts/analyze_anchor.py
../common/build_dataset.py
../common/train_pairwise.py
../common/train_continuous_pairwise.py
```

`train_continuous_pairwise.py` is the key redesign. It trains both phases in
one process and writes a single `metrics.json` plus `anchor_summary.json` for
each run.

## Example Commands

Prepare datasets only:

```bash
cd /path/to/Hasse_experiments/01_2_hasse_after_warmup
python3 scripts/run_anchor_grid.py \
  --prepare-only \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only
```

Run one smoke-test pair:

```bash
cd /path/to/Hasse_experiments/01_2_hasse_after_warmup
python3 scripts/run_anchor_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

Run the full matched grid:

```bash
cd /path/to/Hasse_experiments/01_2_hasse_after_warmup
python3 scripts/run_anchor_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

Optional diagnostic control:

```bash
cd /path/to/Hasse_experiments/01_2_hasse_after_warmup
python3 scripts/run_anchor_grid.py \
  --conditions rnd_rnd,rnd_hasse,rnd_samernd \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --local-files-only \
  --analyze
```

## Interpretation

If `Rnd -> Hasse` improves final metrics over `Rnd -> Rnd`, the result supports
the claim that Hasse is useful as a late-stage structural anchor.

If both conditions show a small switch-time dip but recover differently, the dip
should be treated as a transient effect of changing the active training set.

If `Rnd -> Rnd` still shows a large dip under continuous optimizer/scheduler
training, run the optional `Rnd -> SameRnd` diagnostic before making a paper
claim based on trajectory shape.
