# Experiment 3.2: Hasse versus Other Anchors

## Goal

This experiment compares the Hasse anchor against four budget-matched control
families:

```text
Ext -> Rnd -> Hasse            + Aux   (reused from 04_full_curriculum_with_hasse_aux)
Ext -> Rnd -> Rnd              + Aux   (trained here; random pool may include Hasse)
Ext -> Rnd -> SmallGap         + Aux   (trained here; gap-1..3 pool may include Hasse)
Ext -> Rnd -> NonHasseRnd      + Aux   (trained here; Hasse excluded when possible)
Ext -> Rnd -> NonHasseSmallGap + Aux   (trained here; non-Hasse gap-1..3 pool)
```

## Conditions

```text
nonhasse_rnd_unc       Ext -> Rnd -> NonHasseRnd + Unc
nonhasse_rnd_mis       Ext -> Rnd -> NonHasseRnd + Mis
nonhasse_rnd_rnd       Ext -> Rnd -> NonHasseRnd + Rnd
nonhasse_rnd_ext       Ext -> Rnd -> NonHasseRnd + Ext
nonhasse_smallgap_unc  Ext -> Rnd -> NonHasseSmallGap + Unc
nonhasse_smallgap_mis  Ext -> Rnd -> NonHasseSmallGap + Mis
nonhasse_smallgap_rnd  Ext -> Rnd -> NonHasseSmallGap + Rnd
nonhasse_smallgap_ext  Ext -> Rnd -> NonHasseSmallGap + Ext
rnd_unc                Ext -> Rnd -> Rnd + Unc
rnd_mis                Ext -> Rnd -> Rnd + Mis
rnd_rnd                Ext -> Rnd -> Rnd + Rnd
rnd_ext                Ext -> Rnd -> Rnd + Ext
smallgap_unc           Ext -> Rnd -> SmallGap + Unc
smallgap_mis           Ext -> Rnd -> SmallGap + Mis
smallgap_rnd           Ext -> Rnd -> SmallGap + Rnd
smallgap_ext           Ext -> Rnd -> SmallGap + Ext
```

The paired Hasse+Aux rows are read from
`../04_full_curriculum_with_hasse_aux/runs` during analysis and relabeled as
`hasse_unc`, `hasse_mis`, `hasse_rnd`, and `hasse_ext`.

## Budget Matching

Every control anchor matches the Hasse pair count per movie before adding the
same Aux selector. `Rnd` samples from the full pair pool and may include Hasse
cover relations. `SmallGap` samples gap-1..3 pairs and may also include Hasse
cover relations. `NonHasseRnd` and `NonHasseSmallGap` are negative controls
that remove the Hasse anchor from the candidate pool when enough candidates
remain. Diagnostics are written to
`analysis_outputs/anchor_test_budget_diagnostics.csv`.

## Example Commands

Smoke test:

```bash
cd <repo>/Hasse_experiments/03_2_anchors
python3 scripts/run_anchor_test_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --conditions nonhasse_rnd_unc,nonhasse_smallgap_unc,rnd_unc,smallgap_unc \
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
cd <repo>/Hasse_experiments/03_2_anchors
python3 scripts/run_anchor_test_grid.py \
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
python3 scripts/analyze_anchor_test.py \
  --runs-dir runs \
  --hasse-runs-dir ../04_full_curriculum_with_hasse_aux/runs \
  --hasse-analysis-dir ../04_full_curriculum_with_hasse_aux/analysis_outputs \
  --output-dir analysis_outputs
```

Plot after analysis:

```bash
python3 scripts/plot_anchor_test.py \
  --trajectory analysis_outputs/anchor_test_step_trajectory.csv \
  --output-dir ../figures/03_2_anchors \
  --plot postswitch
```

## Outputs

```text
03_2_anchors/datasets/
03_2_anchors/runs/
03_2_anchors/analysis_outputs/
../figures/03_2_anchors/
```
