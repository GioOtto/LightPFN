# User guide

**English** · [Italiano](../it/GUIDA.md)

LightPFN provides a classifier and a quantile regressor with the scikit-learn interface. Both use a
pretrained network. `fit()` prepares the labelled context, and prediction uses that context without
updating the weights.

## Installation and weights

```bash
pip install lightpfn
```

LightPFN requires Python 3.10 or later and PyTorch 2.6 or later. For GPU inference, install a PyTorch build
with CUDA or ROCm support for your GPU.

The released package resolves weights from the [Hugging Face repository](https://huggingface.co/ueuegio/LightPFN)
at `9bada8372358f06ff6db9a4e283f59c6928929ba`. The first fit loads `config.json` and `model.safetensors` from `classifier/` or
`regressor/`, as appropriate, downloading them if needed. Use `revision` to select a different revision. A custom
`repo_id` requires an explicit `revision`. `cache_dir` chooses the cache location and `local_files_only=True`
restricts Hugging Face loading to cached files.

Pass `checkpoint` for a local safetensors directory, a safetensors file with an adjacent `config.json`,
or a compatible PyTorch checkpoint (loaded with `weights_only=True`). Pass `model` for an in-memory
network. These arguments are mutually exclusive. When both `repo_id` and `revision` are omitted,
`LIGHTPFN_WEIGHTS_DIR` can point to a local directory containing the `classifier/` and `regressor/`
subdirectories.

## API and defaults

```text
LightPFNClassifier(
    device="auto", n_estimators=8, max_context="auto", random_state=0,
    cache_context=True, multiclass="decomp", *, max_features=500, model=None,
    checkpoint=None, precision="auto", n_threads=None, chunk_rows=2048,
    chunk_cells="auto", batch_cells="auto", fold=True, seed=None, repo_id=None,
    revision=None, cache_dir=None, local_files_only=False,
)
LightPFNRegressor(
    device="auto", n_estimators=8, max_context="auto", random_state=0,
    cache_context=True, *, max_features=500, model=None, checkpoint=None,
    precision="auto", n_threads=None, query_rows=4096, chunk_cells="auto",
    batch_cells="auto", fold="auto", log_skew=1.0, repo_id=None,
    revision=None, cache_dir=None, local_files_only=False,
)
```

| Parameter | Effect |
|---|---|
| `n_estimators` | Positive integer. Members vary feature order, categorical codes and other input views. Classification pools probabilities by normalized geometric mean. Regression averages quantiles in the original target units. |
| `random_state` | Seed for reproducible context sampling and ensemble construction. In the classifier, `seed` is a keyword-only compatibility alias accepted when `random_state` is `0` or `None`. |
| `cache_context` | `True` keeps encoded contexts for reuse. `False` defers context encoding to each prediction call. |
| `fold` | Enables an inference-equivalent folded network to reduce memory passes. For the regressor, `"auto"` enables folding on CUDA and ROCm. |
| `n_threads` | Sets PyTorch's thread count when supplied. |
| `chunk_rows`, `query_rows` | Classification and regression query-block controls, respectively. |
| `chunk_cells`, `batch_cells` | Execution budgets for cell chunks and estimator batches. |

## Inputs and outputs

Call `fit(X, y, cat="auto")` with a NumPy array or pandas DataFrame, and pass the same columns in the
same order at prediction. Missing feature values are accepted. DataFrame category, string, object
and boolean columns use a vocabulary set during fit. For pandas categorical columns it contains the declared
levels, including unused levels. Missing values and values outside the fitted vocabulary are encoded as NaN. With the categorical adapter, `cat="auto"` also recognizes numeric columns whose non-missing
values are integers with 2 to 20 distinct levels. Pass a per-column boolean mask to set these roles
explicitly. `cat=None` skips numeric detection. For DataFrames the classifier still uses the
categorical dtypes with `cat=None`, while the regressor treats the resulting codes as numeric.

### Classification

`predict(X)` returns labels. `predict_proba(X)` returns one column per class in `classes_` order.
The head supports 2 to 10 classes natively. For 3 to 10 classes, `multiclass="decomp"` combines the
native probabilities with eligible one-vs-rest and coupled one-vs-one probabilities. When the number
of pairs exceeds the limit, the most confused pairs are selected using training-only leave-one-out
confusion. GPU execution batches compatible binary tasks. Use `multiclass="native"` for only the
native head within this range. Above 10 classes, both settings use three balanced class hierarchies.

### Regression

`predict(X)` estimates the predictive mean by integrating the estimated quantile function with constant tails.
`predict_quantiles(X, quantiles=None)` returns 999 quantiles per row at levels 0.001 through 0.999. Pass a
one-dimensional sequence of levels in `[0, 1]` to interpolate these quantiles. Levels below 0.001 and above
0.999 return the nearest endpoint. The ensemble cycles identity and sign-flipped target views. For strictly
positive targets with adjusted sample skewness of at least `log_skew` (default `1.0`), it also uses log and
negative-log views. `log_skew=None` disables the log views.
When migrating from development builds with residual boosting, remove the experimental `boost`
arguments. The release uses the quantile ensemble described here.

## Context and memory

| `max_context` | Training rows per member |
|---|---|
| `"auto"` on CUDA or ROCm | Uses all rows up to 200,000. Above that, the budget depends on retained width and total GPU memory. |
| `"auto"` on CPU or compatible Vulkan checkpoints | Caps classification at 20,000 rows and regression at 50,000 rows. |
| `None` | Disables context row subsampling. Auxiliary classifiers still use the rows relevant to their subproblem. |
| Positive integer | Sets an explicit row cap per member. For classification it must be at least the number of classes. |

Below 28 GiB of GPU memory, the automatic GPU budget stays at 200,000 rows. From 28 GiB it allows
25 million cells per member, rising to 50 million from 56 GiB. Dividing the cell budget by the
retained width gives a row budget bounded between 200,000 and 500,000. With multiple members it is
also bounded by the larger of 200,000 and 75% of the supplied rows, rounded down. When subsampling,
members use complementary samples stratified by class or target quantile.

`max_features=500` applies a training-only univariate screen after filtering inactive columns. A column with
both finite and missing values stays eligible. `max_features=None` disables the screen. The regressor then
keeps every input column. The classifier still filters inactive columns and can assign narrower feature
subsets to some members on wide tables. Use `n_estimators=1, max_context=None, max_features=None` for one
ensemble member with row subsampling and column screening disabled. For classification within the native
class range, add `multiclass="native"` to use only the native head.

The GPU implementation can share uploaded tables and statistics, process large contexts in chunks,
and stream attention with smaller intermediate buffers. Cached prediction can retry a CUDA/ROCm
out-of-memory failure with smaller query blocks. Under `max_context="auto"`, supported GPU paths can
also retry with fewer training rows and issue a warning when the context shrinks. Explicit row
settings preserve the chosen context size, so a fit can fail if it exceeds available memory.

## Devices and precision

Use `device="cuda"` or `"cuda:<index>"` for CUDA or ROCm, or `"cpu"` for CPU inference. CPU speed is
outside the performance targets for these weights. `device="auto"` uses CUDA or ROCm when available,
then looks for Vulkan, then uses the CPU. The default `hybrid_ha` checkpoints fall back to CPU with a
warning if auto selects Vulkan. Explicit Vulkan requires a compatible checkpoint.
[Vulkan compatibility](VULKAN.md)

`precision="auto"` uses fp16 on supported CUDA/ROCm paths for contexts of at least 2,048 cells and
fp32 otherwise. Use `precision="fp32"` to force full precision. Explicit `"fp16"` requires a CUDA/ROCm
fit device. Optimized NVIDIA CUDA paths can use Triton when available, with PyTorch fallbacks.
Triton compiles each kernel variant on its first use and keeps it in its disk cache, so the first fits on a
fresh machine or container are slower. `lightpfn.warmup()` (optionally `lightpfn.warmup("cuda:1")`)
compiles the variants that the default configurations reach up front, on synthetic tables, and leaves the global
random states unchanged; on devices without Triton it returns at once.

| Environment variable | Effect |
|---|---|
| `LIGHTPFN_DEVICE` | Replaces automatic device selection with the given device. |
| `LIGHTPFN_WEIGHTS_DIR` | Loads local task subdirectories when both Hugging Face source options are omitted. |
| `LIGHTPFN_VULKAN_ADAPTER` | Selects a Vulkan adapter by index or name substring. An explicit device index takes precedence. |
| `LIGHTPFN_ICL_ANCHORS` | Overrides the inference hub size for hub-and-spoke weights. |
| `LIGHTPFN_FUSE_DISABLE` | Comma-separated switches for execution paths. `triton` disables Triton and `cellbudget` restores the base automatic GPU row budget. |

## From 1.x to 2.0

The default weights, ensemble and preprocessing have changed, so predictions change. Install
`lightpfn==1.5.1` to retain the old inference behavior. The 1.5 package can also explicitly select the
old weights by passing `revision="00a2536cfd76dbac121e63b1da99b580c2be67c3"` to either estimator.

Use keyword arguments when migrating. In 2.0, shared positional parameters start with `device`,
`n_estimators`, `max_context`, `random_state`, and `cache_context`. Model and checkpoint selection
are keyword-only. See the constructors above for the full order.
