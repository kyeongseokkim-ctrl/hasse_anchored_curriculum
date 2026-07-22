# Experiment 5.1: Short Warm-Up Reinitialized Ablation

## Goal

Test which non-Hasse auxiliary data should be added to the Hasse anchor after a
random warm start.

Main comparison:

```text
1Rnd -> Hasse + Unc
vs
1Rnd -> Hasse + Mis
vs
1Rnd -> Hasse + Rnd
vs
1Rnd -> Hasse + Ext
vs
1Rnd -> Rnd
```

The first epoch is identical across conditions. At the start of the second
stage, the warm-start model scores non-Hasse candidate pairs. Mis and Unc are
then sampled from this scored pool and added to Hasse pairs.

The `1Rnd -> Rnd` baseline uses a phase-2 random set matched to the
per-context size of `Hasse + Aux`. This is the direct baseline for asking
whether the Hasse+Aux construction beats another random phase with the same
budget.

## Hypothesis

Uncertain low-margin pairs should be better late-stage auxiliary data than
currently misranked pairs.

Expected claim:

```text
Hasse provides the anchor.
Unc improves late-stage refinement by resolving uncertainty.
Mis can become error chasing and hurt generalization.
```

## Warm-Start Procedure

For each matched data/train seed:

1. Train the model for 1 epoch on Random pairs.
2. Save the phase-1 checkpoint.
3. Use this checkpoint to score non-Hasse candidate pairs.
4. Build Mis, Unc, Rnd, and Ext auxiliary sets from the candidate pool.
5. Continue training from the same phase-1 checkpoint.

## Auxiliary Pool

Candidate pool:

```text
full pairs \ Hasse pairs
```

For each candidate pair, compute the warm-start signed margin:

```text
margin = score(preferred item) - score(dispreferred item)
```

Selectors:

```text
Mis: candidate pairs with margin < 0
Unc: candidate pairs with smallest abs(margin)
Rnd: random candidate pairs from the same non-Hasse pool
Ext: largest tier-gap candidate pairs from the same non-Hasse pool
```

## Budget Matching

Mis and Unc can have different available sizes. Therefore, do not use all
available Mis or all available Unc directly.

For each seed:

1. Count available Mis pairs.
2. Count available Unc pairs under the chosen uncertainty rule.
3. Set:

```text
n = min(#Mis, #Unc)
```

4. Sample exactly `n` pairs from Mis.
5. Sample exactly `n` pairs from Unc.
6. Sample exactly `n` pairs from the non-Hasse candidate pool for Rnd.
7. Select exactly `n` largest-gap pairs from the non-Hasse candidate pool for Ext.
8. Add each sampled auxiliary set to the same Hasse set.
9. Sample a separate phase-2 random baseline with the same per-context size as
   `Hasse + sampled Aux(n)`.

Final phase-2 training sets:

```text
Hasse + sampled Unc(n)
Hasse + sampled Mis(n)
Hasse + sampled Rnd(n)
Hasse + sampled Ext(n)
Random matched to |Hasse + sampled Aux(n)|
```

If budget matching is per-context, compute `n_x = min(#Mis_x, #Unc_x)` for each
context and sample per-context.

## Training Conditions

Condition A:

```text
Phase 1: Random, 1 epoch
Phase 2: Hasse + Unc(n), 1 epoch
```

Condition B:

```text
Phase 1: Random, 1 epoch
Phase 2: Hasse + Mis(n), 1 epoch
```

Condition C:

```text
Phase 1: Random, 1 epoch
Phase 2: Hasse + Rnd(n), 1 epoch
```

Condition D:

```text
Phase 1: Random, 1 epoch
Phase 2: Hasse + Ext(n), 1 epoch
```

Condition E:

```text
Phase 1: Random, 1 epoch
Phase 2: Rnd matched to Hasse+Aux budget, 1 epoch
```

## Recommended Seed Grid

Use a matched grid:

```text
data seeds:  41, 42, 43, 44
train seeds: 41, 42, 43, 44
total: 16 matched runs per condition
```

## Metrics

Report final held-out metrics after phase 2:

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
- auxiliary gap distribution
- auxiliary margin distribution

## Main Tables

Table 1: final performance.

```text
Method | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20
1Rnd -> Hasse + Unc
1Rnd -> Hasse + Mis
1Rnd -> Hasse + Rnd
1Rnd -> Hasse + Ext
1Rnd -> Rnd
```

Table 2: paired differences.

```text
Metric | Unc - Mis | CI | Wins | p-value
Metric | Unc - Rnd | CI | Wins | p-value
Metric | Unc - Rnd->Rnd | CI | Wins | p-value
Metric | Hasse+Rnd - Rnd->Rnd | CI | Wins | p-value
```

Table 3: auxiliary diagnostics.

```text
Seed | #Mis | #Unc | n | Hasse size | Hasse+n size
```

## Files To Produce Later

Suggested structure:

```text
05_1_short_warmup_reinitialized_ablation/
  README.md
  scripts/
  datasets/
  aux_pairs/
  runs/
  analysis_outputs/
```

Expected analysis output:

```text
analysis_outputs/aux_summary.md
analysis_outputs/aux_results.csv
analysis_outputs/aux_paired_tests.csv
analysis_outputs/aux_budget_diagnostics.csv
```

## Scripts

Implemented scripts:

```text
scripts/build_aux_base_dataset.py
scripts/build_aux_pairs.py
scripts/train_aux.py
scripts/analyze_aux.py
scripts/run_aux_grid.py
```

The scripts write new artifacts only under this folder:

```text
05_1_short_warmup_reinitialized_ablation/datasets/
05_1_short_warmup_reinitialized_ablation/aux_pairs/
05_1_short_warmup_reinitialized_ablation/runs/
05_1_short_warmup_reinitialized_ablation/analysis_outputs/
```

Shared code is vendored in:

```text
../common/build_dataset.py
../common/train_pairwise.py
```

Raw MovieLens data is expected at:

```text
../data/ml-25m/
```

or can be supplied with `--ml25m-dir`.

## Example Commands

Prepare datasets only:

```bash
cd /path/to/Hasse_experiments/05_1_short_warmup_reinitialized_ablation
python3 scripts/run_aux_grid.py \
  --prepare-only \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only
```

Run a single smoke test:

```bash
cd /path/to/Hasse_experiments/05_1_short_warmup_reinitialized_ablation
python3 scripts/run_aux_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```

Run the full matched grid:

```bash
cd /path/to/Hasse_experiments/05_1_short_warmup_reinitialized_ablation
python3 scripts/run_aux_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```

Run only the added Ext condition on top of existing outputs:

```bash
cd /path/to/Hasse_experiments/05_1_short_warmup_reinitialized_ablation
python3 scripts/run_aux_grid.py \
  --data-seeds 41,42,43,44 \
  --train-seeds 41,42,43,44 \
  --conditions ext \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --analyze
```

Optional LoRA mode requires `peft`:

```bash
cd /path/to/experiments
python3 -m pip install -r requirements-lora.txt

cd /path/to/Hasse_experiments/05_1_short_warmup_reinitialized_ablation
python3 scripts/run_aux_grid.py \
  --data-seeds 42 \
  --train-seeds 42 \
  --ml25m-dir /path/to/ml-25m \
  --local-files-only \
  --use-lora \
  --analyze
```
