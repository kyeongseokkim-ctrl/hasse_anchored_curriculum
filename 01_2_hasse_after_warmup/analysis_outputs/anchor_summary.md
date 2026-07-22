# Continuous Anchor Experiment Summary

## Final Averages

| Condition | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- |
| rnd_hasse | 0.804160 +/- 0.001158 | 0.624295 +/- 0.000974 | 0.746426 +/- 0.002807 | 0.562718 +/- 0.002502 | 0.574708 +/- 0.010888 | 0.642909 +/- 0.007463 |
| rnd_rnd | 0.802122 +/- 0.001381 | 0.620497 +/- 0.001082 | 0.743381 +/- 0.003132 | 0.558493 +/- 0.002801 | 0.571382 +/- 0.009628 | 0.635578 +/- 0.006849 |

## Paired Differences

| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |
| --- | --- | --- | --- | --- | --- |
| rnd_hasse_minus_rnd_rnd | Full | 0.002038 | 0.000899 | 14/16 | 0.000221 |
| rnd_hasse_minus_rnd_rnd | Gap1 | 0.003799 | 0.001348 | 15/16 | 0.000024 |
| rnd_hasse_minus_rnd_rnd | Spearman | 0.003045 | 0.001557 | 13/16 | 0.000825 |
| rnd_hasse_minus_rnd_rnd | Kendall | 0.004224 | 0.001611 | 15/16 | 0.000052 |
| rnd_hasse_minus_rnd_rnd | NDCG@10 | 0.003327 | 0.009959 | 7/16 | 0.487419 |
| rnd_hasse_minus_rnd_rnd | NDCG@20 | 0.007330 | 0.005870 | 11/16 | 0.017778 |
