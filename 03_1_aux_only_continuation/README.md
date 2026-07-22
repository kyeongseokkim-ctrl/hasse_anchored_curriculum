# Experiment 3.1: Aux-Only Continuation

## Goal

Test whether the auxiliary selector alone can explain the final-stage gains, or
whether a structural/random backbone is needed. This experiment keeps the same
Ext -> Rnd warm-up used in the curriculum experiments, but replaces the final
Hasse+Aux or Rnd+Aux stage with Aux only:

```text
Ext -> Rnd -> Aux
```

The analysis script combines these Aux-only rows with reused Hasse+Aux rows from
`../04_full_curriculum_with_hasse_aux` and Rnd+Aux rows from `../03_2_anchors`.

## Conditions Trained Here

```text
aux_unc  Ext -> Rnd -> Unc
aux_mis  Ext -> Rnd -> Mis
aux_rnd  Ext -> Rnd -> Rnd
aux_ext  Ext -> Rnd -> Ext
```

This is not meant to be a budget-matched replacement for Hasse+Aux. It asks a
different diagnostic question: whether the auxiliary subset is sufficient
without an anchor/backbone in the final stage.

## Example Commands

Smoke test:

```bash
cd <repo>/Hasse_experiments/03_1_aux_only_continuation
python3 scripts/run_no_anchor_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --conditions aux_rnd \
  --ml25m-dir /path/to/ml-25m \
  --eval-every-steps 100 \
  --intermediate-max-eval-pairs 10000 \
  --intermediate-skip-ranking-metrics \
  --warmup-ratio 0.06 \
  --local-files-only \
  --analyze
```

Full grid:

```bash
cd <repo>/Hasse_experiments/03_1_aux_only_continuation
python3 scripts/run_no_anchor_grid.py \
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

Analysis only:

```bash
python3 scripts/analyze_no_anchor.py \
  --runs-dir runs \
  --hasse-runs-dir ../04_full_curriculum_with_hasse_aux/runs \
  --hasse-analysis-dir ../04_full_curriculum_with_hasse_aux/analysis_outputs \
  --rnd-runs-dir ../03_2_anchors/runs \
  --output-dir analysis_outputs
```

## Outputs

```text
03_1_aux_only_continuation/datasets/
03_1_aux_only_continuation/runs/
03_1_aux_only_continuation/analysis_outputs/
```

Analysis files:

```text
analysis_outputs/no_anchor_results.csv
analysis_outputs/no_anchor_summary.md
analysis_outputs/no_anchor_paired_tests.csv
analysis_outputs/no_anchor_phase_trajectory.csv
analysis_outputs/no_anchor_step_trajectory.csv
```
