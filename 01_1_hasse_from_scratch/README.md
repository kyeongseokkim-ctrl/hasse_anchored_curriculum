# Experiment 1.1: Hasse from Scratch

## Goal

Test whether Hasse pairs are useful when used from scratch, without a random
warm-up stage.

Main comparison:

```text
Rnd
Hasse
```

Both conditions train for one epoch from the same pretrained model. The random
condition uses a per-movie Hasse-matched budget, so the comparison controls for
the number of training pairs and isolates the effect of using Hasse pairs too
early.

## Motivation

The main paper argues that Hasse pairs are most useful as a late local anchor
after broader random or curriculum warm-up. If Hasse underperforms a
budget-matched random set when trained from scratch, this supports the
curriculum interpretation:

```text
Hasse is not an easy standalone replacement for random data.
Hasse is a structured local set whose value appears after warm-up.
```

## Conditions

### Rnd

```text
1 epoch: random pairs, Hasse-matched budget
```

The random pairs are sampled per movie with the same count as the Hasse pairs.

### Hasse

```text
1 epoch: Hasse pairs
```

This trains directly on cover relations with no warm-up.

## Dataset Construction

For each data seed:

1. Build the base MovieLens preference dataset.
2. Copy the Hasse training pairs.
3. Sample a Hasse-budget random set per movie.
4. Copy the held-out movie full-pair test set.

Required pair files:

```text
items.jsonl
pairs_hasse_train.jsonl
pairs_random_hasse_budget_train.jsonl
pairs_test_heldout_movies_full.jsonl
metadata_no_curriculum.json
```

Metadata records Hasse/random pair counts and gap distributions.

## Seed Grid

Use the matched 4 by 4 grid:

```text
data seeds:  41, 42, 43, 44
train seeds: 41, 42, 43, 44
```

This gives 16 matched runs per condition.

## Expected Outputs

```text
01_1_hasse_from_scratch/
  README.md
  scripts/
  datasets/
  runs/
  analysis_outputs/
```

Analysis outputs:

```text
analysis_outputs/no_curriculum_results.csv
analysis_outputs/no_curriculum_step_trajectory.csv
analysis_outputs/no_curriculum_paired_tests.csv
analysis_outputs/no_curriculum_summary.md
```

## Example Commands

Prepare datasets only:

```bash
cd /path/to/Hasse_experiments/01_1_hasse_from_scratch
python3 scripts/run_no_curriculum_grid.py \
  --prepare-only \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only
```

Run one smoke test:

```bash
cd /path/to/Hasse_experiments/01_1_hasse_from_scratch
python3 scripts/run_no_curriculum_grid.py \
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
cd /path/to/Hasse_experiments/01_1_hasse_from_scratch
python3 scripts/run_no_curriculum_grid.py \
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

If `Hasse` underperforms `Rnd`, the result supports the claim that Hasse should
not be treated as a universally superior training set. Instead, it is a
structured local set whose practical role is late-stage anchoring after broader
coverage has already been learned.
