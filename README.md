<div align="center">
  <h1>LightPFN 2</h1>

  <p>
    <a href="https://pypi.org/project/LightPFN/"><img alt="PyPI" src="https://img.shields.io/pypi/v/lightpfn?style=for-the-badge&color=black&label=PyPI" /></a>
    <a href="https://pypi.org/project/LightPFN/"><img alt="Total PyPI downloads" src="https://img.shields.io/pepy/dt/lightpfn?style=for-the-badge&label=downloads&labelColor=black&color=brightgreen" /></a>
    <a href="https://huggingface.co/ueuegio/LightPFN"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Weights-Hugging_Face-black?style=for-the-badge&logo=huggingface&logoColor=white" /></a>
    <a href="https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf"><img alt="Paper (PDF)" src="https://img.shields.io/badge/Paper-PDF-darkred?style=for-the-badge" /></a>
  </p>

  <img src="https://raw.githubusercontent.com/GioOtto/LightPFN/main/docs/assets/banner.png" width="100%" alt="LightPFN" />

  <p><strong>Tabular foundation models for classification (27.5M parameters) and regression (27.7M parameters).</strong></p>
  <p>Pretrained only on synthetic data. scikit-learn estimators designed for GPU inference.</p>

  <p>
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/en/GUIDE.md">User guide</a> &nbsp;&nbsp;
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/en/RESULTS.md">Results</a> &nbsp;&nbsp;
    <a href="https://github.com/GioOtto/LightPFN/blob/main/docs/en/TRAINING.md">Training</a>
  </p>
  <p><strong>English</strong> &nbsp; <a href="https://github.com/GioOtto/LightPFN/blob/main/README.it.md">Italiano</a></p>
</div>

LightPFN is a transformer pretrained on synthetic tables for in-context learning. `fit()` prepares the
training table as context. The estimator uses that context to predict without updating the model weights.
Pretraining uses neither distillation nor weights or outputs from other tabular foundation models.

- **Classification.** `LightPFNClassifier` supports 2 to 10 classes natively. For more classes, `fit()` builds class
  hierarchies. Use `predict()` for labels and `predict_proba()` for class probabilities.
- **Regression.** `LightPFNRegressor` returns the predictive mean with `predict()` and quantiles with
  `predict_quantiles()`.

## Install

```bash
pip install lightpfn
```

LightPFN requires Python 3.10 or later and PyTorch 2.6 or later. For GPU inference, install a PyTorch build with CUDA or ROCm support for your GPU.

By default, the first `fit()` loads the estimator's checkpoint from Hugging Face at the revision pinned
in the package (`9bada8372358f06ff6db9a4e283f59c6928929ba`) and downloads it if it is missing from the cache.

## Quick start

```python
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split

from lightpfn import LightPFNClassifier, LightPFNRegressor

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)
clf = LightPFNClassifier().fit(X_train, y_train)
proba = clf.predict_proba(X_test)

X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
reg = LightPFNRegressor().fit(X_train, y_train)
mean = reg.predict(X_test)
quantiles = reg.predict_quantiles(X_test)
```

Both estimators accept NumPy arrays and pandas DataFrames. They handle missing feature values and pandas
category, string, object and boolean columns directly. With `fit(cat="auto")`, they also detect numeric columns
with a small number of distinct integer values as categorical. The estimators work with scikit-learn
`Pipeline`, `GridSearchCV`, `clone` and `cross_val_score`.

## Parameters

| Parameter | Meaning |
|---|---|
| `device` | `"auto"` by default. Selects the inference device. |
| `n_estimators` | Number of ensemble members. The default is `8`. |
| `max_context` | `"auto"` adapts the context size. `None` disables row subsampling. A positive integer caps the training rows per member and must be at least the class count for classification. |
| `random_state` | Random seed for reproducible sampling and ensemble construction. |

**Advanced.** On wide tables, `max_features=500` screens columns using only the training data.
`max_features=None` disables the screen. The classifier's `multiclass="decomp"` (default) supplements native
multiclass predictions with binary predictions, while `"native"` uses native multiclass predictions alone
within the native class range. `cache_context` controls reuse of fitted contexts across prediction calls.
`precision` selects numerical precision. Weight loading options control the checkpoint source, revision
and local cache. [User guide](https://github.com/GioOtto/LightPFN/blob/main/docs/en/GUIDE.md)

## Devices

LightPFN 2.0 targets GPUs via CUDA or ROCm in PyTorch. Both use `"cuda"` or `"cuda:<index>"`. CPU inference
works with `"cpu"`. By default, `"auto"` looks for CUDA or ROCm, then Vulkan, then CPU. `LIGHTPFN_DEVICE`
overrides `"auto"`. The 2.0 checkpoints require PyTorch. If automatic device selection finds Vulkan
for these checkpoints, it falls back to CPU with a warning. [Vulkan compatibility](https://github.com/GioOtto/LightPFN/blob/main/docs/en/VULKAN.md)

## Results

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

<p align="center"><img src="https://raw.githubusercontent.com/GioOtto/LightPFN/main/docs/assets/scaling.png" width="560" alt="Fit and predict time against training rows for LightPFN 2 and six other tabular foundation models" /></p>

Figure 1 of the [paper](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf). Panel (a) shows fit plus prediction time with one member per model, and also
shows LightPFN 2 with eight members and both caps lifted. Panel (b) shows each competitor's time divided by the
single-member LightPFN 2 time on the same table. Crosses mark the first incomplete point shown for each competitor.

## How it works

The table encoder embeds the cells, refines them along columns and rows, and compresses each row to one vector.
In each of ten softmax blocks, the 32 learned tokens and up to `K` labelled hub rows attend to the whole
context. Other context rows and test rows attend to the hub. A seeded stratified order balances class or
target-quantile coverage, and the hub window rotates between blocks. A middle linear-attention block
summarizes the context and learned tokens. Each test row reads that summary independently. The softmax blocks
use dense context attention up to `K` rows. At fixed `K`, their context interaction cost grows linearly beyond
that point. In a one-seed comparison at 5M parameters, the hybrid design's paired 95% intervals versus dense
attention included zero for AUROC on 55 OpenML-CC18 classification tasks and for CRPS on 15 long-context
regression tasks. [Paper](https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf)

## Citation

```bibtex
@misc{ottoboni2026lightpfn2,
  title  = {{LightPFN} 2: Hub-and-Spoke In-Context Learning for Tables with Millions of Rows},
  author = {Ottoboni, Giorgio},
  year   = {2026},
  url    = {https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN2_paper.pdf}
}

@techreport{ottoboni2026lightpfn15,
  title  = {{LightPFN} 1.5: Native categoricals, quantile regression, and fast portable inference under 5 million parameters},
  author = {Ottoboni, Giorgio},
  year   = {2026},
  url    = {https://github.com/GioOtto/LightPFN/blob/main/paper/LightPFN15_report.pdf}
}
```

## License

Code and weights use the [Apache License 2.0](https://github.com/GioOtto/LightPFN/blob/main/LICENSE), with the
attribution notice in [NOTICE](https://github.com/GioOtto/LightPFN/blob/main/NOTICE), as for LightPFN 1.x.
Dependencies keep their own licenses
([THIRD_PARTY_LICENSES](https://github.com/GioOtto/LightPFN/blob/main/docs/THIRD_PARTY_LICENSES.md)).
To keep the 1.5.1 weights and inference behavior, install `lightpfn==1.5.1`.
