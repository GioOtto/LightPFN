# Vulkan backend

**English** · [Italiano](../it/VULKAN.md)

## Checkpoint compatibility

Vulkan supports dense ICL (`icl_mode="dense"`), including the categorical adapter, classification
and quantile regression for compatible checkpoints. Both LightPFN 2.0 checkpoints use
`icl_mode="hybrid_ha"` and require PyTorch on CUDA, ROCm or CPU.

If `device="auto"` selects Vulkan for a hybrid checkpoint, the estimator warns and falls back
to CPU. An explicit `device="vulkan"` or `"vulkan:<index>"` raises `NotImplementedError` on an
available adapter. Setting `LIGHTPFN_DEVICE` to a Vulkan device also makes that choice explicit.

## Running compatible weights

Vulkan runs inference through wgpu on Linux and Windows with a Vulkan-capable GPU and driver.
Compute kernels use WGSL and compile to SPIR-V, with no CUDA, ROCm or Vulkan SDK requirement.
Use compatible dense checkpoints with `checkpoint`, or install the 1.5.1 package with its dense
default checkpoints. [Migration guide](GUIDE.md#from-1x-to-20)

```bash
pip install "lightpfn[vulkan]"
python -c "import lightpfn.vulkan as v; print(v.adapters())"
```

```python
from lightpfn import LightPFNClassifier, LightPFNRegressor

clf = LightPFNClassifier(device="vulkan", checkpoint="path/to/dense/classifier")
reg = LightPFNRegressor(device="vulkan", checkpoint="path/to/dense/regressor")
clf.fit(X_train, y_class)
reg.fit(X_train, y_reg)
quantiles = reg.predict_quantiles(X_test)
```

## Choosing the adapter

`device="vulkan"` looks for a discrete, integrated or virtual GPU, in that order. Pass an index from
`lightpfn.vulkan.adapters()` as `"vulkan:<index>"` to select an adapter directly. With no explicit
index, `LIGHTPFN_VULKAN_ADAPTER` selects by index or a case-insensitive name substring. Pass
`llvmpipe` as the environment variable value to use Mesa's CPU driver for testing.

## Execution and memory

Vulkan uses fp32. Cell embeddings, categorical-statistics projections, column and row stages,
dense ICL and decoder attention run on the GPU. Input statistics and regression quantile readout
use the host. Encoded contexts and scratch buffers use GPU buffers during inference.

With a compatible checkpoint, if the context exceeds a Vulkan buffer limit, automatic selection
can fall back to CPU with a warning. An explicit Vulkan device raises `MemoryError`. A smaller
`max_context` can reduce buffer use. Refit to switch between Vulkan and a PyTorch device.
