# Changelog

All notable changes to this project are listed here. Versions follow [semantic versioning](https://semver.org/).

## 2.0.2 (2026-12-14)

Same weights and Hugging Face revision as 2.0.0 and 2.0.1. Predictions of the cases that worked in 2.0.1 are unchanged.

- Fix crashes on CUDA with very wide tables and `max_features=None` (for example 10,000 features with the default
  eight members), reported in [#5](https://github.com/GioOtto/LightPFN/issues/5). Several Triton kernels put a
  dimension that grows with features times members on the second axis of the launch grid, which CUDA limits to 65,535.
  Every such kernel now uses the first axis, which allows up to 2^31 - 1.
- Fix the PyTorch fallbacks used when a Triton kernel cannot run: fp16 weights in the cell embedding, indexing of
  uint16 ranks on CUDA, and attention batches above 65,535.
- Fix out-of-memory errors in prediction when `fit` had already moved part of the encoded contexts to host memory,
  for example `LightPFNRegressor` with 60,000 features on a 48 GB GPU. Prediction now moves the remaining contexts
  too and loads them one at a time, with the same predictions.
- The synthetic prior code in the repository supports scikit-learn 1.10, which changed a private tree constructor.
- The tests now cover the launch limits, the fallbacks and wide tables. `tests/test_triton_ops.py` is part of the
  public tests and of the CI.

## 2.0.1 (2026-12-08)

Same weights and Hugging Face revision as 2.0.0; predictions on finite inputs are unchanged.

- Infinite feature values are now treated as missing values, in `fit` and in prediction, for both estimators.
  2.0.0 raised `ValueError` on them. `auto_categorical` ignores infinities like NaN, and numeric infinities in
  categorical DataFrame columns are missing values instead of category levels.
- New `lightpfn.warmup(device)`: compiles the Triton kernel variants that the default configurations reach on the
  CUDA path, once, on synthetic tables drawn from a fixed seed, without changing the global random states. Without
  it, the first fit or prediction that needs a variant compiles it, which adds one to several seconds on a fresh
  machine or container. A rare shape can still compile a kernel on first use.
- Feature values beyond the float32 range become infinite on conversion, and so missing, instead of raising a
  floating-point overflow error when warnings are errors.

## 2.0.0 (2026-12-08)

- New default weights for GPU inference, with a 27.5M-parameter classifier and a 27.7M-parameter
  quantile regressor. Both use hub-and-spoke in-context learning. Predictions change from 1.5.1.
- Both estimators default to `n_estimators=8`, `max_context="auto"` and `max_features=500`.
  The classifier defaults to `multiclass="decomp"`, combining native and binary predictions,
  and uses class hierarchies beyond its native class range. Regression combines quantiles from
  target views, with `log_skew=1.0`.
- Constructor arguments now start with `device`, and `model` and `checkpoint` are keyword-only.
  The release removes `aggregation`, `feature_views`, `icl_anchors`, and the experimental
  regression options `boost`, `boost_eta`, `boost_folds` and `boost_dist` from intermediate
  builds. `LIGHTPFN_ICL_ANCHORS` remains available.
- Adaptive GPU row budgets, shared table and statistics buffers, streaming attention and smaller
  query blocks on memory pressure reduce inference memory use. Optional Triton kernels accelerate
  supported NVIDIA CUDA paths, with PyTorch fallbacks.
- The new checkpoints run through PyTorch on CUDA, ROCm and CPU. Vulkan continues to support
  compatible dense checkpoints, including those from 1.5.1.
- Code and weights are available under Apache 2.0.
  [Release paper](paper/LightPFN2_paper.pdf)

## 1.5.1 (2026-11-11)

Inference fixes and faster GPU inference, with the same weights, architecture and Hugging Face revision as 1.5.0.
In fp32, predictions are bit-identical to 1.5.0. In fp16 the 2D GEMM fix below changes the rounding (largest
probability difference 6.4e-4 over 60 folds of 12 OpenML tasks, identical argmax); the speedups below keep cached
predictions bit-identical, and one-pass predictions match the two-step path up to float rounding.

- One-pass inference for `cache_context=False` on CUDA/ROCm: when the training and test rows fit in one piece,
  the context is encoded and the test rows predicted in a single pass that shares every row-wise operation
  (`LightPFN.encode_predict_logits`, `encode_predict_quantiles`). About half the GPU kernel launches of the
  fold models in bagging. `LIGHTPFN_FUSE_DISABLE=onepass` restores the two-step path.
- `LightPFNRegressor(cache_context=False)`, as in the classifier: the fit keeps its inputs and each prediction
  encodes them, for fold models predicted once.
- The fp16 weight view now covers every projection that inference autocast runs in fp16 (cell embedding,
  categorical adapter, attention-scale MLPs), so autocast no longer casts their weights at every call.
  Bit-identical to 1.5.0 in fp16.
- DataFrame conversion and `cat="auto"` detection work on whole dtype blocks and on category codes instead of
  one pandas call per column (2-3x less host time in `fit` on tables with many categorical columns).
  Identical outputs.
- With the TabArena protocol on an RTX 5090, training is 1.17x faster than 1.5.0 with the fixes above on 31 classification tasks
  (1.32x on tables up to 3,000 rows) and 1.42x on 8 regression tasks; prediction 1.03x. Against 1.1.0:
  1.65x training and 1.64x prediction in classification.
- Evaluate the reduced-precision attention-scale MLP with 2D GEMMs on CUDA/ROCm. This removes the fp16
  strided-batched cuBLAS operation reported failing on a torch 2.15/CUDA 13.2 stack. CPU, fp32 and training
  keep their existing computation. This does not suppress CUDA exceptions or promise recovery from a
  damaged CUDA context.
- Avoid pandas `dropna()` allocations while detecting categorical NumPy-backed numeric columns; nullable
  extension columns retain their existing handling.
- Batch the GPU activation checks with infinity-norm reductions, preserving metadata padding and float64
  target units. The check transfers a single boolean to the host.
- `LightPFNRegressor.to()` updates the fitted engine's device metadata as well as its tensors, fixing
  GPU-to-CPU inference and subsequent device moves.
- Missing modern model subfolders now raise the original download/cache error. Root-level classification
  weights are loaded only for an explicitly requested historical 1.0/1.1 revision, preventing a partial
  offline cache from selecting old weights silently.

## 1.5.0 (2026-11-10)

Update of LightPFN with regression, native categorical columns, wide tables and faster GPU inference. Same
package, Hugging Face repository and API; the 1.1 weights stay available at their pinned revision.

- New default classification weights with a categorical adapter; `cat="auto"` detects categorical inputs.
- The classification weights are fine-tuned on synthetic tables with 64 to 500 features (pretraining stopped at
  100): better on wide tables, unchanged elsewhere within noise.
- Public `LightPFNRegressor`, quantiles, two-member default, `max_context=50000`, `log_skew=2.0`.
- `precision="auto"` uses fp16 on supported CUDA/ROCm GPUs, with fp32 retries for non-finite blocks.
- Separate `classifier/` and `regressor/` safetensors folders on the same HF repository; immutable package pin.
- 1.1 root weights remain available at their original revision. Predictions change with the new defaults.
- Vulkan supports the categorical adapter and regression in fp32. Both estimators use CUDA/ROCm, then Vulkan,
  then CPU under `device="auto"` (overridden by `LIGHTPFN_DEVICE`). Fits exceeding Vulkan buffer limits fall
  back to CPU with a warning under auto and raise `MemoryError` with explicit Vulkan; `to()` uses torch devices.
- Vulkan runs cell embeddings, categorical-statistics projections, column/row stages, ICL and decoder attention
  on the GPU; column/category statistics, rank lookup, regression target normalization and quantile head readout
  stay on the host. On RX 7900 XT, probabilities agree with torch CPU within 2.6e-5 with identical argmax up to
  12,000 context rows with high-cardinality categoricals; regression quantiles agree within 5.5e-5 relative up
  to 40,000 context rows. Measured larger-context 1.5 workloads are 3 to 7 times faster than CPU; small tables
  can be slower. Intel/NVIDIA Vulkan drivers use the same code but have not been benchmarked.

## 1.1.0 (2026-10-09)

- `LightPFNClassifier` now defaults to `n_estimators=4`, the configuration reported as
  "LightPFN (default)" on TabArena. Predictions change and CPU fit is about four times slower; pass
  `n_estimators=1` for the previous behaviour.

## 1.0.0 (2026-10-08)

First public release.

- Model: LightPFN v1, 4,603,088 parameters, the final long-context checkpoint described in the technical
  report. Weights in `model.safetensors` on Hugging Face (`ueuegio/LightPFN`), pinned by commit.
- `LightPFNClassifier`: scikit-learn estimator (`fit`, `predict_proba`, `predict`, `score`), compatible with
  `Pipeline`, `GridSearchCV` and `clone`; ensembles over feature and class-slot permutations; stratified
  context subsampling above `max_context`.
- pandas input: columns of category, string, object or bool dtype are encoded as ordinal codes of the
  training categories, with missing and unseen values as NaN (`categories_`, `is_categorical_`).
- Devices: `device="auto"` picks CUDA or ROCm through PyTorch, else a Vulkan GPU, else the CPU.
- Vulkan backend (`lightpfn.vulkan`, extra `vulkan`): WGSL compute kernels run through wgpu on AMD, Intel
  and NVIDIA GPUs, Linux and Windows, with the same predictions as PyTorch up to rounding.
- Faster inference with the same predictions: cache-blocked cell stages, a folded copy of the network and
  estimator batching on the GPU.
- Optional `cache_context=False` defers context encoding to prediction and releases it afterwards, for validation fold models used once. The default keeps contexts cached.
- Safe loading: safetensors with a JSON config, or PyTorch files with `weights_only=True`; no pickle fallback.
- Training code: synthetic priors (graph and rule), chunked data streaming, data-parallel training, and the
  evaluation harness used in the report (install from source with the `train` and `eval` extras).
- `Config.cat_adapter`: an experimental categorical adapter, off by default and not used by the released
  weights.
