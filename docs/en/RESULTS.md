# Results

**English** · [Italiano](../it/RISULTATI.md)

## LightPFN 2.0

The local LightPFN 2.0 evaluation uses the first official split of each TabArena task (51 tasks)
and the BeyondArena `core2k lite` slice (142 tasks). The models use the package's GPU defaults.
[Paper and evaluation protocol](../../paper/LightPFN2_paper.pdf)

### Official TabArena and BeyondArena runs

The TabArena maintainers reran LightPFN 2 (2.0.0) with the official pipeline on all 816 TabArena-v0.1 splits and
all 2,000 BeyondArena `core2k` splits: **1,619 Elo, 21st of 117** on TabArena and **1,214 Elo, 16th of 50** on
BeyondArena ([autogluon/tabarena#779](https://github.com/autogluon/tabarena/pull/779)). Several inference defaults
were chosen or checked on the Lite suites below: eight members, the regressor without residual boosting, the
200,000-row base GPU context and its adaptive budget above that size, and the 500-feature screen. The network
weights were selected on development data only.

### TabArena-Lite

We ran LightPFN 2 on one RTX PRO 6000 and combined its results with the TabArena-Lite snapshot's cached results
for the same splits (December 2026). LightPFN 2 ranks **20th of 115** single-method configurations by Elo. The
comparison excludes multi-method systems. We measured LightPFN with a warm kernel compilation cache. Competitor
timings reflect their original hardware and conditions. The Lite benchmarks were used to select inference settings.

| Tasks | Elo (95% bootstrap interval) |
|---|---:|
| All tasks | 1,613 (+78 / -77) |
| Classification | 1,629 (+95 / -102) |
| Regression | 1,724 (+174 / -148) |

Across all tasks, the benchmark reports **0.54 s per 1,000 training rows** and **0.06 s per 1,000 test rows**
for LightPFN 2. The benchmark's training procedure includes bagging and refit. No entry with a higher Elo has
a shorter training, prediction or total time: LightPFN 2 is on the Elo versus training, prediction and total
time Pareto fronts overall and in the classification and regression views.

On the same Lite leaderboard, LightPFN 2.0 gains **200 Elo** over LightPFN 1.5 (1,413). Tuned and ensembled CatBoost scores 1,383,
LightGBM 1,385 and XGBoost 1,348. Default CatBoost scores 1,338. Tuned and ensembled CatBoost reports
2,839 s of training per 1,000 training rows, including CPU tuning.

Causilo 1.5, Kumo Tabular and LimiX-2 lead the all-task comparison, with Elo scores from 2,058 to 2,143.

### BeyondArena-Lite

On the 142 tasks in BeyondArena's `core2k lite` slice, LightPFN 2 scores **1,228 Elo (+32 / -30, 95% bootstrap interval)**
and ranks **15th of 49** single-method configurations. It has the shortest reported prediction time in this
comparison, **0.22 s per 1,000 test rows**.

### Large tables

Synthetic binary classification on one RTX PRO 6000 (96 GB), with 20,000 test rows and one timed fit and
prediction per setting. The runner preloads the LightPFN weights.

| Training table | Fit and predict, one estimator with the whole table in context | Fit and predict, defaults (8 estimators, adaptive context) |
|---|---:|---:|
| 10M rows × 20 features | 26 s | 14 s |
| 10M rows × 500 features | 13 min (61 GiB peak GPU memory increase) | 3.6 min |

In a separate comparison on the same GPU, we timed one fit and probability prediction per setting on synthetic
binary tables with 20 features and 1,000 test rows. Models used one ensemble member with exposed row, context
and column caps lifted where supported. FirePFN used `feature_selection="none"` and `max_context_rows=None`.
The standard limit was 20 minutes per competitor point. The extended FirePFN ladder used a longer limit.

| Model | 1M rows: fit and predict | Largest table completed |
|---|---:|---:|
| **LightPFN 2** | **3.7 s** | 20M rows (**10M in 25 s**) |
| FirePFN | 41 s | 50M rows (10M in 4.7 min) |
| TabICLv2 | 93 s | 2.1M rows |
| Kumo Tabular S | 109 s | 1M rows |
| Kumo Tabular | 365 s | 1M rows |
| Causilo 1.5 | 414 s | 1M rows (out of memory at 2.1M) |
| LimiX-2 | Timed out at 20 min | 524k rows |

On the 1,048,576-training-row table, AUC on the 1,000 test rows was 0.903 for Kumo Tabular, 0.904 for
Causilo 1.5 and 0.895 for LightPFN 2.
At 20M rows the one-pass memory requirement exceeds available GPU memory, so LightPFN 2 uses a slower
memory-saving path (706 s).
FirePFN is faster there (614 s) and also completes 50M rows (27 min). LightPFN 2 was tested up to 20M rows.

### Limitations

The large-table measurements above are synthetic, with one run per setting. The training curriculum
covers up to 500 features. The default univariate screen on wider tables can discard features useful
only in interaction. Long contexts use a seed-dependent stratified ordering. On BeyondArena-Lite,
TabPFN-3.5-fast has higher Elo and shorter reported training and total time. The paper reports the
test design, scaling results for regression, and comparisons with dense attention.

## History

### TabArena, official leaderboard of 1.5.1

Leaderboard of 11 November 2026 ([TabArena Space](https://huggingface.co/spaces/TabArena/leaderboard), data
commit `e0723ee`). The TabArena maintainers ran **lightpfn 1.5.1** on all 816 splits of TabArena-v0.1 with the
official protocol (eight-fold bagging with refit, `8x1` validation) in its default configuration: four
classification estimators or two regression members, no search space, RTX PRO 6000. They marked the result as
verified; nothing is imputed ([PR #719](https://github.com/autogluon/tabarena/pull/719)). Views with imputed
models excluded:

| View (LightPFN 1.5.1) | Datasets | Position | Elo (95% CI) | Train / predict (s per 1K rows) | Default CatBoost |
|---|---:|---:|---:|---:|---:|
| **All tasks, all splits** | 51 | **31st of 99** | **1447 (+53 / -61)** | 0.23 / 0.019 | 43rd, 1383 |
| All tasks, Lite (first split) | 51 | 30th of 99 | 1433 (+54 / -58) | 0.24 / 0.019 | 45th, 1358 |
| **Classification, all splits** | 38 | **28th of 103** | **1468 (+63 / -62)** | 0.24 / 0.019 | 41st, 1388 |
| Binary, all splits | 30 | 29th of 103 | 1451 (+67 / -62) | 0.19 / 0.014 | 36th, 1408 |
| Multiclass, all splits | 8 | 25th of 103 | 1559 (+146 / -98) | 0.37 / 0.024 | 59th, 1326 |
| **Regression, all splits** | 13 | **47th of 101** | **1431 (+129 / -99)** | 0.16 / 0.024 | 51st, 1410 |
| All tasks, small datasets | | 27th of 99 | 1462 (+73 / -60) | 0.29 / 0.024 | 49th, 1323 |
| All tasks, medium datasets | | 49th of 99 | 1446 (+116 / -116) | 0.08 / 0.015 | 32nd, 1584 |

Elo is computed among the methods of each view, so values are not comparable across rows. With imputed models
included (the default view of the page), LightPFN 1.5.1 is 31st of 110 with Elo 1426 (+49 / -55).

Selected methods, all tasks, all splits. Times are TabArena's medians in seconds per 1,000 rows; tuned entries
include their search time.

| Position | Method | Elo | 95% CI | Train | Predict |
|---:|---|---:|---:|---:|---:|
| 1 | Kumo-Tabular (default) | 2024 | +159 / -106 | 2.39 | 0.253 |
| 2 | LimiX-2 (default) | 2001 | +141 / -90 | 30.94 | 9.028 |
| 7 | TabPFN-3.5 (default) | 1903 | +104 / -67 | 1.84 | 0.473 |
| 9 | Kumo-Tabular-Small (default) | 1826 | +80 / -58 | 0.80 | 0.092 |
| 20 | TabICLv2 (default) | 1592 | +60 / -54 | 0.75 | 0.139 |
| 23 | TabDPT-1.3 (default) | 1547 | +61 / -42 | 0.57 | 0.176 |
| 26 | RealMLP (tuned + ensembled) | 1506 | +42 / -42 | 2950.72 | 11.975 |
| 30 | TabM (tuned + ensembled) | 1451 | +43 / -37 | 2450.13 | 2.247 |
| **31** | **LightPFN 1.5.1 (default)** | **1447** | **+53 / -61** | **0.23** | **0.019** |
| 33 | LightGBM (tuned + ensembled) | 1434 | +28 / -29 | 417.05 | 2.639 |
| 35 | CatBoost (tuned + ensembled) | 1424 | +31 / -35 | 1346.21 | 0.344 |
| 36 | CatBoost (tuned) | 1412 | +31 / -33 | 1346.21 | 0.038 |
| 43 | CatBoost (default) | 1383 | +42 / -38 | 5.88 | 0.025 |
| 44 | XGBoost (tuned + ensembled) | 1378 | +28 / -31 | 693.49 | 1.689 |
| 68 | XGBoost (default) | 1214 | +33 / -39 | 1.94 | 0.123 |
| 75 | LightGBM (default) | 1189 | +37 / -35 | 1.96 | 0.142 |
| 92 | RandomForest (default) | 1000 | +48 / -59 | 0.43 | 0.054 |

Over all 51 datasets and in classification, the Elo point estimate of LightPFN 1.5.1 is above every tree-based
method, tuned and ensembled ones included. Its interval overlaps those of the tuned gradient-boosting entries
and of default CatBoost, so against them this is not a clear win; default XGBoost and LightGBM are more than 200
points lower, with separate intervals. In regression, the first support of LightPFN on the leaderboard, it is
above default CatBoost (1410) with overlapping intervals, and below the tuned gradient-boosting entries (1442 to 1522);
the larger foundation models are far ahead (Kumo-Tabular-Small 2130, TabICLv2 1712). As with
1.1, the weak spot is the medium datasets (49th of 99, where default CatBoost is 32nd).

LightPFN 1.5.1 is on the Pareto front of Elo against training time in every view of the table above, and against
prediction time in every view except the medium datasets: over all tasks only KNN trains faster and only EBM
predicts faster, both with a much lower Elo. In regression its training time is the lowest of all 101 entries.
TabArena timed LightPFN on a GPU and the tree-based methods on a CPU, so the time axis compares setups as they
were run, not algorithms on equal hardware. On the same hardware the maintainers measured 1.5.0 at 0.290 s train and 0.019 s predict per 1,000
rows over all tasks, and 1.5.1 at 0.235 and 0.019, with the same Elo.
