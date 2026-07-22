# Auxiliary Experiment Summary

## Final Averages

| Condition | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- |
| unc | 0.794494 | 0.618559 | 0.726330 | 0.544542 | 0.549037 | 0.616463 |
| mis | 0.785983 | 0.615309 | 0.707175 | 0.528484 | 0.551030 | 0.614962 |
| rnd | 0.803927 | 0.624788 | 0.746006 | 0.561819 | 0.567250 | 0.634981 |
| ext | 0.802907 | 0.624948 | 0.743946 | 0.560400 | 0.567349 | 0.633350 |
| rnd_rnd | 0.801524 | 0.620424 | 0.742919 | 0.557571 | 0.561485 | 0.627976 |

## Paired Differences

| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |
| --- | --- | --- | --- | --- | --- |
| unc_minus_mis | Full | 0.008511 | 0.024488 | 15/16 | 0.470241 |
| unc_minus_mis | Gap1 | 0.003250 | 0.012009 | 10/16 | 0.572603 |
| unc_minus_mis | Spearman | 0.019155 | 0.054756 | 15/16 | 0.467411 |
| unc_minus_mis | Kendall | 0.016058 | 0.045489 | 15/16 | 0.463447 |
| unc_minus_mis | NDCG@10 | -0.001993 | 0.044526 | 5/16 | 0.925249 |
| unc_minus_mis | NDCG@20 | 0.001501 | 0.044520 | 6/16 | 0.943656 |
| unc_minus_rnd | Full | -0.009433 | 0.013929 | 3/16 | 0.169435 |
| unc_minus_rnd | Gap1 | -0.006229 | 0.007721 | 2/16 | 0.106074 |
| unc_minus_rnd | Spearman | -0.019676 | 0.030070 | 3/16 | 0.183416 |
| unc_minus_rnd | Kendall | -0.017276 | 0.025752 | 3/16 | 0.173241 |
| unc_minus_rnd | NDCG@10 | -0.018213 | 0.034486 | 7/16 | 0.277984 |
| unc_minus_rnd | NDCG@20 | -0.018518 | 0.029657 | 6/16 | 0.203093 |
| unc_minus_rnd_rnd | Full | -0.007031 | 0.013746 | 6/16 | 0.292859 |
| unc_minus_rnd_rnd | Gap1 | -0.001865 | 0.007618 | 10/16 | 0.609518 |
| unc_minus_rnd_rnd | Spearman | -0.016589 | 0.029446 | 5/16 | 0.248455 |
| unc_minus_rnd_rnd | Kendall | -0.013028 | 0.025406 | 5/16 | 0.291628 |
| unc_minus_rnd_rnd | NDCG@10 | -0.012448 | 0.033986 | 7/16 | 0.447126 |
| unc_minus_rnd_rnd | NDCG@20 | -0.011513 | 0.029036 | 8/16 | 0.411304 |
| rnd_minus_rnd_rnd | Full | 0.002403 | 0.001700 | 12/16 | 0.008754 |
| rnd_minus_rnd_rnd | Gap1 | 0.004365 | 0.001919 | 14/16 | 0.000213 |
| rnd_minus_rnd_rnd | Spearman | 0.003087 | 0.003236 | 12/16 | 0.060108 |
| rnd_minus_rnd_rnd | Kendall | 0.004248 | 0.003092 | 12/16 | 0.010379 |
| rnd_minus_rnd_rnd | NDCG@10 | 0.005765 | 0.010656 | 8/16 | 0.266858 |
| rnd_minus_rnd_rnd | NDCG@20 | 0.007005 | 0.009385 | 8/16 | 0.132470 |
| ext_minus_rnd_rnd | Full | 0.001383 | 0.002211 | 12/16 | 0.202535 |
| ext_minus_rnd_rnd | Gap1 | 0.004524 | 0.001723 | 14/16 | 0.000051 |
| ext_minus_rnd_rnd | Spearman | 0.001028 | 0.004520 | 10/16 | 0.634963 |
| ext_minus_rnd_rnd | Kendall | 0.002829 | 0.004000 | 13/16 | 0.152455 |
| ext_minus_rnd_rnd | NDCG@10 | 0.005864 | 0.008376 | 10/16 | 0.156369 |
| ext_minus_rnd_rnd | NDCG@20 | 0.005374 | 0.007444 | 9/16 | 0.144687 |
| ext_minus_rnd | Full | -0.001020 | 0.001594 | 7/16 | 0.192541 |
| ext_minus_rnd | Gap1 | 0.000160 | 0.001500 | 8/16 | 0.823488 |
| ext_minus_rnd | Spearman | -0.002060 | 0.003154 | 7/16 | 0.184230 |
| ext_minus_rnd | Kendall | -0.001419 | 0.002829 | 7/16 | 0.301945 |
| ext_minus_rnd | NDCG@10 | 0.000099 | 0.007723 | 9/16 | 0.978586 |
| ext_minus_rnd | NDCG@20 | -0.001631 | 0.005102 | 7/16 | 0.505997 |
| ext_minus_unc | Full | 0.008413 | 0.013966 | 13/16 | 0.218625 |
| ext_minus_unc | Gap1 | 0.006389 | 0.007286 | 13/16 | 0.081261 |
| ext_minus_unc | Spearman | 0.017616 | 0.030407 | 12/16 | 0.235875 |
| ext_minus_unc | Kendall | 0.015857 | 0.025826 | 13/16 | 0.210326 |
| ext_minus_unc | NDCG@10 | 0.018312 | 0.032361 | 9/16 | 0.246440 |
| ext_minus_unc | NDCG@20 | 0.016887 | 0.029024 | 10/16 | 0.233967 |
| ext_minus_mis | Full | 0.016924 | 0.020102 | 15/16 | 0.092902 |
| ext_minus_mis | Gap1 | 0.009639 | 0.009339 | 15/16 | 0.043908 |
| ext_minus_mis | Spearman | 0.036771 | 0.045285 | 15/16 | 0.104012 |
| ext_minus_mis | Kendall | 0.031915 | 0.037237 | 15/16 | 0.087686 |
| ext_minus_mis | NDCG@10 | 0.016319 | 0.034995 | 9/16 | 0.336016 |
| ext_minus_mis | NDCG@20 | 0.018388 | 0.035862 | 10/16 | 0.291677 |
| mis_minus_rnd_rnd | Full | -0.015542 | 0.020173 | 1/16 | 0.121368 |
| mis_minus_rnd_rnd | Gap1 | -0.005115 | 0.009245 | 7/16 | 0.256681 |
| mis_minus_rnd_rnd | Spearman | -0.035744 | 0.045416 | 1/16 | 0.114149 |
| mis_minus_rnd_rnd | Kendall | -0.029086 | 0.037335 | 1/16 | 0.117567 |
| mis_minus_rnd_rnd | NDCG@10 | -0.010455 | 0.031491 | 9/16 | 0.490021 |
| mis_minus_rnd_rnd | NDCG@20 | -0.013014 | 0.033212 | 7/16 | 0.416700 |
