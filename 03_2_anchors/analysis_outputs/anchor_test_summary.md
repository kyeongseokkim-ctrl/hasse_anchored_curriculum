# Anchor Backbone Ablation Summary

Hasse+Aux rows are reused from the full-curriculum experiment; Rnd+Aux, SmallGap+Aux, NonHasseRnd+Aux, and NonHasseSmallGap+Aux anchor rows are trained here.

## Final Averages

| Condition | Full | Gap1 | Spearman | Kendall | NDCG@10 | NDCG@20 |
| --- | --- | --- | --- | --- | --- | --- |
| hasse_unc | 0.804118 +/- 0.001190 | 0.624344 +/- 0.000918 | 0.745684 +/- 0.002897 | 0.562363 +/- 0.002485 | 0.581952 +/- 0.010987 | 0.643432 +/- 0.007987 |
| rnd_unc | 0.803459 +/- 0.001184 | 0.622483 +/- 0.000878 | 0.744998 +/- 0.002865 | 0.560311 +/- 0.002461 | 0.569493 +/- 0.010117 | 0.633554 +/- 0.006709 |
| smallgap_unc | 0.805192 +/- 0.001009 | 0.623844 +/- 0.000897 | 0.748569 +/- 0.002452 | 0.563902 +/- 0.002087 | 0.571245 +/- 0.010594 | 0.636655 +/- 0.007028 |
| nonhasse_rnd_unc | 0.801594 +/- 0.001032 | 0.618635 +/- 0.000810 | 0.742687 +/- 0.002660 | 0.557062 +/- 0.002142 | 0.552151 +/- 0.009806 | 0.620408 +/- 0.006388 |
| nonhasse_smallgap_unc | 0.803419 +/- 0.001352 | 0.621156 +/- 0.001037 | 0.745562 +/- 0.003035 | 0.560512 +/- 0.002682 | 0.549088 +/- 0.008826 | 0.622970 +/- 0.005454 |
| hasse_mis | 0.803801 +/- 0.001335 | 0.623833 +/- 0.000991 | 0.745422 +/- 0.003213 | 0.561751 +/- 0.002734 | 0.577355 +/- 0.010190 | 0.639619 +/- 0.007109 |
| rnd_mis | 0.801544 +/- 0.001248 | 0.620309 +/- 0.001086 | 0.741647 +/- 0.003005 | 0.557016 +/- 0.002585 | 0.563288 +/- 0.008336 | 0.630998 +/- 0.005729 |
| smallgap_mis | 0.803743 +/- 0.000943 | 0.622764 +/- 0.000680 | 0.745508 +/- 0.002491 | 0.561349 +/- 0.001963 | 0.565185 +/- 0.010098 | 0.636410 +/- 0.006236 |
| nonhasse_rnd_mis | 0.799786 +/- 0.001068 | 0.618785 +/- 0.000726 | 0.738619 +/- 0.002622 | 0.553567 +/- 0.002033 | 0.554632 +/- 0.008868 | 0.622338 +/- 0.005696 |
| nonhasse_smallgap_mis | 0.803000 +/- 0.001427 | 0.621313 +/- 0.001044 | 0.744722 +/- 0.003360 | 0.559717 +/- 0.002856 | 0.550757 +/- 0.008811 | 0.620478 +/- 0.006344 |
| hasse_rnd | 0.805544 +/- 0.001056 | 0.624729 +/- 0.000962 | 0.748886 +/- 0.002645 | 0.564723 +/- 0.002380 | 0.573801 +/- 0.011293 | 0.639887 +/- 0.007308 |
| rnd_rnd | 0.802878 +/- 0.001399 | 0.621219 +/- 0.001179 | 0.744453 +/- 0.003224 | 0.559664 +/- 0.002820 | 0.560846 +/- 0.010257 | 0.630847 +/- 0.006341 |
| smallgap_rnd | 0.805349 +/- 0.001158 | 0.623382 +/- 0.000920 | 0.749244 +/- 0.002756 | 0.564393 +/- 0.002390 | 0.567457 +/- 0.010526 | 0.635592 +/- 0.007599 |
| nonhasse_rnd_rnd | 0.800935 +/- 0.001042 | 0.619156 +/- 0.001113 | 0.741575 +/- 0.002451 | 0.555875 +/- 0.002175 | 0.547361 +/- 0.010854 | 0.622490 +/- 0.007010 |
| nonhasse_smallgap_rnd | 0.801726 +/- 0.001293 | 0.618563 +/- 0.000988 | 0.743244 +/- 0.002939 | 0.557127 +/- 0.002687 | 0.549716 +/- 0.012961 | 0.623045 +/- 0.008698 |
| hasse_ext | 0.804612 +/- 0.001283 | 0.625059 +/- 0.001012 | 0.746542 +/- 0.003095 | 0.563479 +/- 0.002643 | 0.577229 +/- 0.011935 | 0.641620 +/- 0.008201 |
| rnd_ext | 0.802091 +/- 0.001352 | 0.621222 +/- 0.001360 | 0.742848 +/- 0.002996 | 0.558354 +/- 0.002740 | 0.546342 +/- 0.011559 | 0.621637 +/- 0.007330 |
| smallgap_ext | 0.804922 +/- 0.000987 | 0.623878 +/- 0.000934 | 0.747720 +/- 0.002423 | 0.563534 +/- 0.002183 | 0.566440 +/- 0.010052 | 0.635533 +/- 0.007113 |
| nonhasse_rnd_ext | 0.800381 +/- 0.001338 | 0.618052 +/- 0.001265 | 0.740610 +/- 0.003118 | 0.555151 +/- 0.002749 | 0.549738 +/- 0.009732 | 0.621267 +/- 0.006837 |
| nonhasse_smallgap_ext | 0.800496 +/- 0.001163 | 0.619108 +/- 0.001014 | 0.740297 +/- 0.002687 | 0.555123 +/- 0.002383 | 0.548441 +/- 0.013577 | 0.622701 +/- 0.008874 |

## Paired Differences

| Comparison | Metric | Mean diff. | 95% CI half | Wins | p-value |
| --- | --- | --- | --- | --- | --- |
| hasse_unc_minus_rnd_unc | Full | 0.000659 | 0.001580 | 9/16 | 0.387983 |
| hasse_unc_minus_rnd_unc | Gap1 | 0.001861 | 0.001815 | 13/16 | 0.045147 |
| hasse_unc_minus_rnd_unc | Spearman | 0.000686 | 0.003134 | 10/16 | 0.647643 |
| hasse_unc_minus_rnd_unc | Kendall | 0.002052 | 0.003058 | 9/16 | 0.173145 |
| hasse_unc_minus_rnd_unc | NDCG@10 | 0.012459 | 0.010370 | 9/16 | 0.021730 |
| hasse_unc_minus_rnd_unc | NDCG@20 | 0.009878 | 0.009716 | 10/16 | 0.046746 |
| hasse_unc_minus_smallgap_unc | Full | -0.001074 | 0.001184 | 3/16 | 0.072483 |
| hasse_unc_minus_smallgap_unc | Gap1 | 0.000500 | 0.001334 | 9/16 | 0.436678 |
| hasse_unc_minus_smallgap_unc | Spearman | -0.002885 | 0.002448 | 3/16 | 0.023917 |
| hasse_unc_minus_smallgap_unc | Kendall | -0.001539 | 0.002403 | 6/16 | 0.192496 |
| hasse_unc_minus_smallgap_unc | NDCG@10 | 0.010707 | 0.013024 | 9/16 | 0.100136 |
| hasse_unc_minus_smallgap_unc | NDCG@20 | 0.006777 | 0.010597 | 9/16 | 0.192966 |
| hasse_unc_minus_nonhasse_rnd_unc | Full | 0.002524 | 0.001612 | 12/16 | 0.004498 |
| hasse_unc_minus_nonhasse_rnd_unc | Gap1 | 0.005708 | 0.001850 | 16/16 | 0.000009 |
| hasse_unc_minus_nonhasse_rnd_unc | Spearman | 0.002997 | 0.003349 | 12/16 | 0.075770 |
| hasse_unc_minus_nonhasse_rnd_unc | Kendall | 0.005301 | 0.003108 | 13/16 | 0.002444 |
| hasse_unc_minus_nonhasse_rnd_unc | NDCG@10 | 0.029802 | 0.012931 | 14/16 | 0.000188 |
| hasse_unc_minus_nonhasse_rnd_unc | NDCG@20 | 0.023024 | 0.010592 | 14/16 | 0.000325 |
| hasse_unc_minus_nonhasse_smallgap_unc | Full | 0.000699 | 0.001763 | 7/16 | 0.411714 |
| hasse_unc_minus_nonhasse_smallgap_unc | Gap1 | 0.003188 | 0.002382 | 13/16 | 0.012121 |
| hasse_unc_minus_nonhasse_smallgap_unc | Spearman | 0.000122 | 0.003145 | 6/16 | 0.935236 |
| hasse_unc_minus_nonhasse_smallgap_unc | Kendall | 0.001851 | 0.003188 | 8/16 | 0.234849 |
| hasse_unc_minus_nonhasse_smallgap_unc | NDCG@10 | 0.032865 | 0.018604 | 13/16 | 0.001871 |
| hasse_unc_minus_nonhasse_smallgap_unc | NDCG@20 | 0.020462 | 0.013443 | 10/16 | 0.005447 |
| hasse_mis_minus_rnd_mis | Full | 0.002258 | 0.001202 | 14/16 | 0.001151 |
| hasse_mis_minus_rnd_mis | Gap1 | 0.003524 | 0.001855 | 14/16 | 0.001048 |
| hasse_mis_minus_rnd_mis | Spearman | 0.003774 | 0.002563 | 12/16 | 0.006765 |
| hasse_mis_minus_rnd_mis | Kendall | 0.004736 | 0.002368 | 15/16 | 0.000681 |
| hasse_mis_minus_rnd_mis | NDCG@10 | 0.014066 | 0.011070 | 12/16 | 0.016186 |
| hasse_mis_minus_rnd_mis | NDCG@20 | 0.008621 | 0.007460 | 13/16 | 0.026350 |
| hasse_mis_minus_smallgap_mis | Full | 0.000058 | 0.001083 | 10/16 | 0.910161 |
| hasse_mis_minus_smallgap_mis | Gap1 | 0.001069 | 0.001658 | 9/16 | 0.189336 |
| hasse_mis_minus_smallgap_mis | Spearman | -0.000086 | 0.002152 | 8/16 | 0.933069 |
| hasse_mis_minus_smallgap_mis | Kendall | 0.000402 | 0.002259 | 10/16 | 0.709613 |
| hasse_mis_minus_smallgap_mis | NDCG@10 | 0.012170 | 0.010866 | 12/16 | 0.030582 |
| hasse_mis_minus_smallgap_mis | NDCG@20 | 0.003209 | 0.008034 | 9/16 | 0.407895 |
| hasse_mis_minus_nonhasse_rnd_mis | Full | 0.004015 | 0.001846 | 14/16 | 0.000324 |
| hasse_mis_minus_nonhasse_rnd_mis | Gap1 | 0.005049 | 0.002107 | 13/16 | 0.000128 |
| hasse_mis_minus_nonhasse_rnd_mis | Spearman | 0.006803 | 0.003894 | 14/16 | 0.002037 |
| hasse_mis_minus_nonhasse_rnd_mis | Kendall | 0.008185 | 0.003600 | 14/16 | 0.000214 |
| hasse_mis_minus_nonhasse_rnd_mis | NDCG@10 | 0.022723 | 0.016994 | 10/16 | 0.012166 |
| hasse_mis_minus_nonhasse_rnd_mis | NDCG@20 | 0.017281 | 0.010626 | 11/16 | 0.003453 |
| hasse_mis_minus_nonhasse_smallgap_mis | Full | 0.000801 | 0.001681 | 10/16 | 0.325593 |
| hasse_mis_minus_nonhasse_smallgap_mis | Gap1 | 0.002521 | 0.002164 | 12/16 | 0.025326 |
| hasse_mis_minus_nonhasse_smallgap_mis | Spearman | 0.000700 | 0.003260 | 10/16 | 0.653743 |
| hasse_mis_minus_nonhasse_smallgap_mis | Kendall | 0.002035 | 0.003172 | 10/16 | 0.191681 |
| hasse_mis_minus_nonhasse_smallgap_mis | NDCG@10 | 0.026598 | 0.013411 | 13/16 | 0.000732 |
| hasse_mis_minus_nonhasse_smallgap_mis | NDCG@20 | 0.019141 | 0.008411 | 14/16 | 0.000212 |
| hasse_rnd_minus_rnd_rnd | Full | 0.002666 | 0.001996 | 12/16 | 0.012249 |
| hasse_rnd_minus_rnd_rnd | Gap1 | 0.003510 | 0.002350 | 13/16 | 0.006159 |
| hasse_rnd_minus_rnd_rnd | Spearman | 0.004433 | 0.003723 | 13/16 | 0.022752 |
| hasse_rnd_minus_rnd_rnd | Kendall | 0.005059 | 0.003731 | 12/16 | 0.011217 |
| hasse_rnd_minus_rnd_rnd | NDCG@10 | 0.012955 | 0.014838 | 9/16 | 0.082466 |
| hasse_rnd_minus_rnd_rnd | NDCG@20 | 0.009040 | 0.010410 | 10/16 | 0.083982 |
| hasse_rnd_minus_smallgap_rnd | Full | 0.000195 | 0.001636 | 12/16 | 0.802760 |
| hasse_rnd_minus_smallgap_rnd | Gap1 | 0.001347 | 0.001790 | 11/16 | 0.129437 |
| hasse_rnd_minus_smallgap_rnd | Spearman | -0.000358 | 0.003342 | 10/16 | 0.822318 |
| hasse_rnd_minus_smallgap_rnd | Kendall | 0.000330 | 0.003175 | 11/16 | 0.827656 |
| hasse_rnd_minus_smallgap_rnd | NDCG@10 | 0.006344 | 0.013732 | 10/16 | 0.340412 |
| hasse_rnd_minus_smallgap_rnd | NDCG@20 | 0.004295 | 0.012293 | 9/16 | 0.467998 |
| hasse_rnd_minus_nonhasse_rnd_rnd | Full | 0.004608 | 0.001294 | 15/16 | 0.000002 |
| hasse_rnd_minus_nonhasse_rnd_rnd | Gap1 | 0.005573 | 0.001833 | 16/16 | 0.000010 |
| hasse_rnd_minus_nonhasse_rnd_rnd | Spearman | 0.007310 | 0.002831 | 15/16 | 0.000061 |
| hasse_rnd_minus_nonhasse_rnd_rnd | Kendall | 0.008848 | 0.002407 | 15/16 | 0.000001 |
| hasse_rnd_minus_nonhasse_rnd_rnd | NDCG@10 | 0.026440 | 0.015595 | 12/16 | 0.002553 |
| hasse_rnd_minus_nonhasse_rnd_rnd | NDCG@20 | 0.017397 | 0.012680 | 14/16 | 0.010466 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | Full | 0.003817 | 0.001897 | 13/16 | 0.000646 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | Gap1 | 0.006167 | 0.001922 | 16/16 | 0.000006 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | Spearman | 0.005642 | 0.003921 | 13/16 | 0.007829 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | Kendall | 0.007596 | 0.003868 | 13/16 | 0.000795 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | NDCG@10 | 0.024084 | 0.015567 | 12/16 | 0.004881 |
| hasse_rnd_minus_nonhasse_smallgap_rnd | NDCG@20 | 0.016842 | 0.012378 | 13/16 | 0.010992 |
| hasse_ext_minus_rnd_ext | Full | 0.002522 | 0.002133 | 12/16 | 0.023594 |
| hasse_ext_minus_rnd_ext | Gap1 | 0.003837 | 0.002833 | 13/16 | 0.011285 |
| hasse_ext_minus_rnd_ext | Spearman | 0.003694 | 0.003677 | 11/16 | 0.049064 |
| hasse_ext_minus_rnd_ext | Kendall | 0.005125 | 0.003977 | 12/16 | 0.014972 |
| hasse_ext_minus_rnd_ext | NDCG@10 | 0.030887 | 0.026355 | 12/16 | 0.024603 |
| hasse_ext_minus_rnd_ext | NDCG@20 | 0.019983 | 0.018288 | 11/16 | 0.034251 |
| hasse_ext_minus_smallgap_ext | Full | -0.000309 | 0.001399 | 7/16 | 0.644560 |
| hasse_ext_minus_smallgap_ext | Gap1 | 0.001181 | 0.001412 | 11/16 | 0.094994 |
| hasse_ext_minus_smallgap_ext | Spearman | -0.001178 | 0.002902 | 7/16 | 0.400475 |
| hasse_ext_minus_smallgap_ext | Kendall | -0.000055 | 0.002655 | 9/16 | 0.965060 |
| hasse_ext_minus_smallgap_ext | NDCG@10 | 0.010789 | 0.013430 | 12/16 | 0.107435 |
| hasse_ext_minus_smallgap_ext | NDCG@20 | 0.006086 | 0.009067 | 12/16 | 0.172982 |
| hasse_ext_minus_nonhasse_rnd_ext | Full | 0.004231 | 0.001743 | 16/16 | 0.000113 |
| hasse_ext_minus_nonhasse_rnd_ext | Gap1 | 0.007007 | 0.002369 | 15/16 | 0.000014 |
| hasse_ext_minus_nonhasse_rnd_ext | Spearman | 0.005932 | 0.003510 | 13/16 | 0.002615 |
| hasse_ext_minus_nonhasse_rnd_ext | Kendall | 0.008328 | 0.003088 | 16/16 | 0.000039 |
| hasse_ext_minus_nonhasse_rnd_ext | NDCG@10 | 0.027491 | 0.013393 | 16/16 | 0.000543 |
| hasse_ext_minus_nonhasse_rnd_ext | NDCG@20 | 0.020353 | 0.009916 | 13/16 | 0.000543 |
| hasse_ext_minus_nonhasse_smallgap_ext | Full | 0.004117 | 0.001998 | 14/16 | 0.000526 |
| hasse_ext_minus_nonhasse_smallgap_ext | Gap1 | 0.005951 | 0.001784 | 15/16 | 0.000004 |
| hasse_ext_minus_nonhasse_smallgap_ext | Spearman | 0.006245 | 0.004115 | 12/16 | 0.005552 |
| hasse_ext_minus_nonhasse_smallgap_ext | Kendall | 0.008356 | 0.003553 | 16/16 | 0.000154 |
| hasse_ext_minus_nonhasse_smallgap_ext | NDCG@10 | 0.028787 | 0.016305 | 13/16 | 0.001879 |
| hasse_ext_minus_nonhasse_smallgap_ext | NDCG@20 | 0.018919 | 0.011770 | 13/16 | 0.003753 |
| smallgap_unc_minus_rnd_unc | Full | 0.001733 | 0.001346 | 11/16 | 0.015094 |
| smallgap_unc_minus_rnd_unc | Gap1 | 0.001361 | 0.001815 | 10/16 | 0.130788 |
| smallgap_unc_minus_rnd_unc | Spearman | 0.003571 | 0.002645 | 12/16 | 0.011499 |
| smallgap_unc_minus_rnd_unc | Kendall | 0.003591 | 0.002615 | 12/16 | 0.010412 |
| smallgap_unc_minus_rnd_unc | NDCG@10 | 0.001752 | 0.011573 | 9/16 | 0.751415 |
| smallgap_unc_minus_rnd_unc | NDCG@20 | 0.003101 | 0.008928 | 11/16 | 0.470557 |
| smallgap_mis_minus_rnd_mis | Full | 0.002199 | 0.001363 | 12/16 | 0.003660 |
| smallgap_mis_minus_rnd_mis | Gap1 | 0.002455 | 0.002214 | 13/16 | 0.032035 |
| smallgap_mis_minus_rnd_mis | Spearman | 0.003861 | 0.002510 | 11/16 | 0.005083 |
| smallgap_mis_minus_rnd_mis | Kendall | 0.004334 | 0.002851 | 9/16 | 0.005502 |
| smallgap_mis_minus_rnd_mis | NDCG@10 | 0.001897 | 0.013380 | 9/16 | 0.766698 |
| smallgap_mis_minus_rnd_mis | NDCG@20 | 0.005411 | 0.009025 | 9/16 | 0.220671 |
| smallgap_rnd_minus_rnd_rnd | Full | 0.002471 | 0.001882 | 13/16 | 0.013507 |
| smallgap_rnd_minus_rnd_rnd | Gap1 | 0.002163 | 0.002618 | 12/16 | 0.098528 |
| smallgap_rnd_minus_rnd_rnd | Spearman | 0.004791 | 0.003572 | 12/16 | 0.011960 |
| smallgap_rnd_minus_rnd_rnd | Kendall | 0.004729 | 0.003669 | 12/16 | 0.014953 |
| smallgap_rnd_minus_rnd_rnd | NDCG@10 | 0.006611 | 0.009559 | 11/16 | 0.161113 |
| smallgap_rnd_minus_rnd_rnd | NDCG@20 | 0.004745 | 0.010193 | 9/16 | 0.336787 |
| smallgap_ext_minus_rnd_ext | Full | 0.002831 | 0.001996 | 13/16 | 0.008556 |
| smallgap_ext_minus_rnd_ext | Gap1 | 0.002656 | 0.002059 | 13/16 | 0.014890 |
| smallgap_ext_minus_rnd_ext | Spearman | 0.004872 | 0.003743 | 13/16 | 0.014174 |
| smallgap_ext_minus_rnd_ext | Kendall | 0.005181 | 0.003764 | 14/16 | 0.010273 |
| smallgap_ext_minus_rnd_ext | NDCG@10 | 0.020098 | 0.022178 | 11/16 | 0.072539 |
| smallgap_ext_minus_rnd_ext | NDCG@20 | 0.013896 | 0.015978 | 12/16 | 0.083543 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | Full | 0.001826 | 0.001781 | 12/16 | 0.045123 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | Gap1 | 0.002521 | 0.002053 | 11/16 | 0.019421 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | Spearman | 0.002875 | 0.003407 | 11/16 | 0.092204 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | Kendall | 0.003450 | 0.003422 | 12/16 | 0.048384 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | NDCG@10 | -0.003063 | 0.017219 | 9/16 | 0.709863 |
| nonhasse_smallgap_unc_minus_nonhasse_rnd_unc | NDCG@20 | 0.002562 | 0.010471 | 9/16 | 0.609647 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | Full | 0.003214 | 0.002201 | 14/16 | 0.007131 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | Gap1 | 0.002528 | 0.002197 | 12/16 | 0.026932 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | Spearman | 0.006102 | 0.004403 | 14/16 | 0.009851 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | Kendall | 0.006150 | 0.004216 | 14/16 | 0.007178 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | NDCG@10 | -0.003875 | 0.014379 | 7/16 | 0.574225 |
| nonhasse_smallgap_mis_minus_nonhasse_rnd_mis | NDCG@20 | -0.001860 | 0.009496 | 8/16 | 0.682189 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | Full | 0.000791 | 0.001686 | 10/16 | 0.333284 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | Gap1 | -0.000594 | 0.002011 | 7/16 | 0.538524 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | Spearman | 0.001668 | 0.003003 | 11/16 | 0.254794 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | Kendall | 0.001252 | 0.003250 | 10/16 | 0.424320 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | NDCG@10 | 0.002355 | 0.017842 | 7/16 | 0.782253 |
| nonhasse_smallgap_rnd_minus_nonhasse_rnd_rnd | NDCG@20 | 0.000555 | 0.013378 | 6/16 | 0.930756 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | Full | 0.000115 | 0.001787 | 10/16 | 0.893132 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | Gap1 | 0.001056 | 0.001847 | 10/16 | 0.241877 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | Spearman | -0.000313 | 0.003675 | 9/16 | 0.858404 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | Kendall | -0.000028 | 0.003423 | 9/16 | 0.986172 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | NDCG@10 | -0.001297 | 0.013379 | 7/16 | 0.839131 |
| nonhasse_smallgap_ext_minus_nonhasse_rnd_ext | NDCG@20 | 0.001435 | 0.009515 | 10/16 | 0.752363 |
