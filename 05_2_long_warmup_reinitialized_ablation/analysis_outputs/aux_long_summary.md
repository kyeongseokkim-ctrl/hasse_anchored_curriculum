# Long Auxiliary Experiment Summary

## Final Averages

| Condition | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- |
| unc | 0.803786 | 0.624868 | 0.744668 | 0.561690 | 0.567799 | 0.639655 |
| mis | 0.803895 | 0.624951 | 0.744889 | 0.561988 | 0.569733 | 0.636880 |
| rnd | 0.805188 | 0.625545 | 0.747635 | 0.564290 | 0.558879 | 0.630768 |
| ext | 0.805181 | 0.626181 | 0.747329 | 0.564479 | 0.568168 | 0.637484 |
| rnd_rnd | 0.802632 | 0.622250 | 0.743650 | 0.559472 | 0.558852 | 0.631421 |

## Paired Differences

| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |
| --- | --- | --- | --- | --- | --- |
| unc_minus_mis | Full | -0.000109 | 0.001216 | 8/16 | 0.850984 |
| unc_minus_mis | Gap1 | -0.000083 | 0.002028 | 8/16 | 0.931370 |
| unc_minus_mis | Spearman | -0.000221 | 0.001935 | 7/16 | 0.810933 |
| unc_minus_mis | Kendall | -0.000298 | 0.002064 | 6/16 | 0.762192 |
| unc_minus_mis | NDCG@10 | -0.001934 | 0.007464 | 8/16 | 0.588963 |
| unc_minus_mis | NDCG@20 | 0.002775 | 0.007088 | 9/16 | 0.417027 |
| unc_minus_rnd | Full | -0.001401 | 0.001152 | 5/16 | 0.020366 |
| unc_minus_rnd | Gap1 | -0.000677 | 0.001336 | 7/16 | 0.297093 |
| unc_minus_rnd | Spearman | -0.002967 | 0.001949 | 5/16 | 0.005444 |
| unc_minus_rnd | Kendall | -0.002601 | 0.001997 | 5/16 | 0.014156 |
| unc_minus_rnd | NDCG@10 | 0.008920 | 0.009135 | 8/16 | 0.054965 |
| unc_minus_rnd | NDCG@20 | 0.008887 | 0.007044 | 11/16 | 0.016819 |
| unc_minus_rnd_rnd | Full | 0.001154 | 0.001895 | 9/16 | 0.213728 |
| unc_minus_rnd_rnd | Gap1 | 0.002618 | 0.002093 | 14/16 | 0.017617 |
| unc_minus_rnd_rnd | Spearman | 0.001018 | 0.003464 | 7/16 | 0.540385 |
| unc_minus_rnd_rnd | Kendall | 0.002218 | 0.003400 | 9/16 | 0.184728 |
| unc_minus_rnd_rnd | NDCG@10 | 0.008947 | 0.011340 | 12/16 | 0.113349 |
| unc_minus_rnd_rnd | NDCG@20 | 0.008234 | 0.009441 | 12/16 | 0.082742 |
| rnd_minus_rnd_rnd | Full | 0.002556 | 0.001665 | 13/16 | 0.005152 |
| rnd_minus_rnd_rnd | Gap1 | 0.003295 | 0.001822 | 12/16 | 0.001559 |
| rnd_minus_rnd_rnd | Spearman | 0.003985 | 0.003344 | 11/16 | 0.022651 |
| rnd_minus_rnd_rnd | Kendall | 0.004818 | 0.003100 | 12/16 | 0.004731 |
| rnd_minus_rnd_rnd | NDCG@10 | 0.000027 | 0.010809 | 9/16 | 0.995847 |
| rnd_minus_rnd_rnd | NDCG@20 | -0.000652 | 0.007529 | 8/16 | 0.855942 |
| ext_minus_rnd_rnd | Full | 0.002549 | 0.001851 | 12/16 | 0.010258 |
| ext_minus_rnd_rnd | Gap1 | 0.003931 | 0.001718 | 14/16 | 0.000202 |
| ext_minus_rnd_rnd | Spearman | 0.003679 | 0.003707 | 11/16 | 0.051575 |
| ext_minus_rnd_rnd | Kendall | 0.005007 | 0.003303 | 12/16 | 0.005599 |
| ext_minus_rnd_rnd | NDCG@10 | 0.009316 | 0.013543 | 10/16 | 0.163247 |
| ext_minus_rnd_rnd | NDCG@20 | 0.006063 | 0.009272 | 9/16 | 0.183697 |
| ext_minus_rnd | Full | -0.000007 | 0.001274 | 7/16 | 0.990883 |
| ext_minus_rnd | Gap1 | 0.000635 | 0.001504 | 8/16 | 0.382148 |
| ext_minus_rnd | Spearman | -0.000306 | 0.002285 | 8/16 | 0.778913 |
| ext_minus_rnd | Kendall | 0.000189 | 0.002364 | 8/16 | 0.866883 |
| ext_minus_rnd | NDCG@10 | 0.009289 | 0.012793 | 12/16 | 0.142549 |
| ext_minus_rnd | NDCG@20 | 0.006715 | 0.007602 | 11/16 | 0.079255 |
| ext_minus_unc | Full | 0.001394 | 0.001285 | 12/16 | 0.035276 |
| ext_minus_unc | Gap1 | 0.001313 | 0.001148 | 12/16 | 0.027754 |
| ext_minus_unc | Spearman | 0.002660 | 0.002475 | 13/16 | 0.036832 |
| ext_minus_unc | Kendall | 0.002790 | 0.002447 | 13/16 | 0.028123 |
| ext_minus_unc | NDCG@10 | 0.000369 | 0.009984 | 7/16 | 0.938228 |
| ext_minus_unc | NDCG@20 | -0.002172 | 0.007658 | 5/16 | 0.554587 |
| ext_minus_mis | Full | 0.001285 | 0.001210 | 12/16 | 0.038793 |
| ext_minus_mis | Gap1 | 0.001229 | 0.001944 | 9/16 | 0.197689 |
| ext_minus_mis | Spearman | 0.002439 | 0.002163 | 13/16 | 0.029582 |
| ext_minus_mis | Kendall | 0.002491 | 0.002340 | 12/16 | 0.038471 |
| ext_minus_mis | NDCG@10 | -0.001564 | 0.010016 | 9/16 | 0.743809 |
| ext_minus_mis | NDCG@20 | 0.000604 | 0.007451 | 11/16 | 0.865149 |
| mis_minus_rnd_rnd | Full | 0.001263 | 0.002003 | 10/16 | 0.198915 |
| mis_minus_rnd_rnd | Gap1 | 0.002701 | 0.002332 | 13/16 | 0.026040 |
| mis_minus_rnd_rnd | Spearman | 0.001239 | 0.003801 | 8/16 | 0.497653 |
| mis_minus_rnd_rnd | Kendall | 0.002516 | 0.003531 | 9/16 | 0.149627 |
| mis_minus_rnd_rnd | NDCG@10 | 0.010880 | 0.011282 | 11/16 | 0.057671 |
| mis_minus_rnd_rnd | NDCG@20 | 0.005459 | 0.009203 | 11/16 | 0.225405 |
