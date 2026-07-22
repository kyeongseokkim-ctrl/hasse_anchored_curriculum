# Continuous Curriculum Experiment Summary

## Final Averages

| Condition | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- |
| ext_rnd_hasse | 0.805140 +/- 0.000895 | 0.626069 +/- 0.001061 | 0.747257 +/- 0.002192 | 0.564406 +/- 0.001937 | 0.579830 +/- 0.010988 | 0.643981 +/- 0.007871 |
| rnd_rnd_hasse | 0.804605 +/- 0.000844 | 0.625087 +/- 0.001159 | 0.746745 +/- 0.001980 | 0.563530 +/- 0.001831 | 0.569050 +/- 0.010443 | 0.636877 +/- 0.008107 |
| ext_rnd_rnd | 0.803087 +/- 0.000883 | 0.623000 +/- 0.000698 | 0.744019 +/- 0.002218 | 0.560264 +/- 0.001851 | 0.568824 +/- 0.010123 | 0.634486 +/- 0.007131 |
| rnd_rnd_rnd | 0.802474 +/- 0.000967 | 0.621163 +/- 0.000971 | 0.743102 +/- 0.002332 | 0.559058 +/- 0.002020 | 0.562157 +/- 0.010208 | 0.629420 +/- 0.007185 |

## Paired Differences

| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |
| --- | --- | --- | --- | --- | --- |
| ext_effect_with_hasse | Full | 0.000535 | 0.001322 | 8/16 | 0.402127 |
| ext_effect_with_hasse | Gap1 | 0.000983 | 0.002040 | 9/16 | 0.320790 |
| ext_effect_with_hasse | Spearman | 0.000512 | 0.002716 | 9/16 | 0.693217 |
| ext_effect_with_hasse | Kendall | 0.000876 | 0.002789 | 9/16 | 0.513318 |
| ext_effect_with_hasse | NDCG@10 | 0.010780 | 0.010271 | 11/16 | 0.040895 |
| ext_effect_with_hasse | NDCG@20 | 0.007103 | 0.006860 | 12/16 | 0.043298 |
| late_hasse_after_ext | Full | 0.002052 | 0.000994 | 13/16 | 0.000517 |
| late_hasse_after_ext | Gap1 | 0.003069 | 0.001845 | 13/16 | 0.002933 |
| late_hasse_after_ext | Spearman | 0.003239 | 0.001740 | 13/16 | 0.001238 |
| late_hasse_after_ext | Kendall | 0.004142 | 0.001810 | 14/16 | 0.000201 |
| late_hasse_after_ext | NDCG@10 | 0.011006 | 0.009409 | 10/16 | 0.024843 |
| late_hasse_after_ext | NDCG@20 | 0.009494 | 0.005931 | 13/16 | 0.003860 |
| late_hasse_after_rnd | Full | 0.002131 | 0.001001 | 14/16 | 0.000391 |
| late_hasse_after_rnd | Gap1 | 0.003924 | 0.001384 | 15/16 | 0.000022 |
| late_hasse_after_rnd | Spearman | 0.003643 | 0.002307 | 13/16 | 0.004241 |
| late_hasse_after_rnd | Kendall | 0.004472 | 0.001993 | 15/16 | 0.000242 |
| late_hasse_after_rnd | NDCG@10 | 0.006894 | 0.006620 | 12/16 | 0.042285 |
| late_hasse_after_rnd | NDCG@20 | 0.007458 | 0.005838 | 13/16 | 0.015728 |
| full_curriculum_vs_random | Full | 0.002666 | 0.001613 | 13/16 | 0.003077 |
| full_curriculum_vs_random | Gap1 | 0.004906 | 0.002124 | 15/16 | 0.000184 |
| full_curriculum_vs_random | Spearman | 0.004155 | 0.003244 | 12/16 | 0.015492 |
| full_curriculum_vs_random | Kendall | 0.005348 | 0.003239 | 14/16 | 0.003100 |
| full_curriculum_vs_random | NDCG@10 | 0.017673 | 0.012333 | 13/16 | 0.008030 |
| full_curriculum_vs_random | NDCG@20 | 0.014561 | 0.007066 | 13/16 | 0.000525 |
