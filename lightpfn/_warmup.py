"""One-time GPU warm-up: compile the Triton kernel variants before the first real fit.

The CUDA inference path dispatches Triton kernels that specialize on a few compile-time flags (estimator views,
row permutations, categorical columns, cached or one-pass contexts) and on coarse shape classes (narrow or wide
tables, short or long contexts). Each variant compiles on its first call, which costs one to several seconds and
lands inside the first fit or predict that needs it. Triton keeps compiled kernels in its on-disk cache
(``TRITON_CACHE_DIR``, by default ``~/.triton/cache``), so a long-lived machine pays this once; a fresh machine or
container pays it on its first fits. :func:`warmup` pays it up front on synthetic tables drawn from a fixed seed. On an
RTX PRO 6000 with an empty cache, two sets of 24 tables of random shapes, drawn after the grid was set, compiled
nothing on 22 and 23 tables (without the warm-up: 7 tables, up to 28 s); a rare shape class can still compile one
kernel on its first use.

It touches no user data and leaves the global NumPy and PyTorch random states as they were.
"""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

# (context rows, features, categorical features, classes; 0 = regression), chosen to cover the Triton
# specializations that the default configurations reach: one-pass and cached contexts, with and without categorical columns, binary and
# multiclass heads (one-vs-rest and one-vs-one members), narrow tables and the wide paths (above 160 features and
# above the 500-feature screen), small (below the Triton and fp16 thresholds), short and long contexts.
GRID = (
    (200, 4, 0, 2),
    (512, 8, 0, 2),
    (2_048, 10, 0, 2),
    (6_144, 24, 0, 2),
    (6_144, 24, 3, 2),
    (6_144, 24, 0, 5),
    (6_144, 24, 3, 5),
    (20_480, 24, 0, 2),
    (20_480, 24, 3, 6),
    (20_480, 200, 0, 3),
    (2_048, 72, 0, 2),
    (1_536, 200, 0, 2),
    (768, 640, 0, 2),
    (200, 4, 0, 0),
    (512, 8, 0, 0),
    (2_048, 10, 0, 0),
    (6_144, 24, 0, 0),
    (6_144, 24, 3, 0),
    (20_480, 24, 0, 0),
    (2_048, 72, 0, 0),
    (1_536, 200, 0, 0),
    (768, 640, 0, 0),
)
QUERY_ROWS = (64, 5_000)


def _table(rng, n, m, n_cat, n_classes):
    X = rng.standard_normal((n, m)).astype(np.float32)
    if n_cat:
        X[:, :n_cat] = rng.integers(0, 6, size=(n, n_cat))
    X[rng.random((n, m)) < 0.02] = np.nan
    signal = np.nansum(X[:, : min(m, 4)], axis=1)
    if n_classes:
        y = np.digitize(signal, np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1]))
    else:
        y = signal + 0.1 * rng.standard_normal(n)
    return X, y


def warmup(device="auto", *, classification=True, regression=True, n_estimators=8, classifier_kwargs=None,
           regressor_kwargs=None, verbose=False):
    """Compile the GPU kernels of the classifier and the regressor once for this process and Triton cache.

    device: as for the estimators; on a device without the Triton path (CPU, Vulkan, ROCm) nothing is compiled
    and the call only returns. n_estimators: the member count the later fits will use (the default 8; 1 adds the
    single-member variants). classifier_kwargs / regressor_kwargs: extra estimator arguments, for example
    ``repo_id`` and ``revision`` or a local ``checkpoint``, so the networks loaded here are the ones the later
    fits reuse. A case that runs out of GPU memory is skipped and listed. Returns a dict with the device, the number
    of synthetic fits, the skipped cases and the seconds spent.
    """
    from lightpfn.device import kind, resolve_device
    from lightpfn.model import _triton_ops

    start = time.perf_counter()
    dev = resolve_device(device)
    if kind(dev) != "cuda" or not _triton_ops.triton_enabled():
        return {"device": str(dev), "fits": 0, "seconds": 0.0, "skipped": "no Triton kernels on this device"}
    from lightpfn.regressor import LightPFNRegressor
    from lightpfn.sklearn import LightPFNClassifier

    members = sorted({1, int(n_estimators)})
    fits, skipped = 0, []
    np_state = np.random.get_state()
    tdev = torch.device(dev)
    # every GPU's generator is restored, and the kernels launch on the chosen device
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))), torch.cuda.device(tdev):
        try:
            rng = np.random.default_rng(0)
            for n, m, n_cat, n_classes in GRID:
                if (n_classes and not classification) or (not n_classes and not regression):
                    continue
                X, y = _table(rng, n + max(QUERY_ROWS), m, n_cat, n_classes)
                Xc, yc, Xq = X[:n], y[:n], X[n:]
                for ne in members:
                    for cache in (False, True):
                        case = (n, m, n_cat, n_classes, ne, cache)
                        try:
                            if n_classes:
                                est = LightPFNClassifier(device=dev, n_estimators=ne, cache_context=cache,
                                                         **(classifier_kwargs or {}))
                            else:
                                est = LightPFNRegressor(device=dev, n_estimators=ne, cache_context=cache,
                                                        **(regressor_kwargs or {}))
                            est.fit(Xc, yc)
                            for q in QUERY_ROWS:
                                (est.predict_proba if n_classes else est.predict)(Xq[:q])
                            fits += 1
                        except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                            skipped.append((case, type(exc).__name__))
                        except RuntimeError as exc:
                            if "out of memory" not in str(exc).lower():
                                raise
                            skipped.append((case, "out of memory"))
                        finally:
                            est = None
                        if skipped and skipped[-1][0] == case:
                            gc.collect()
                            torch.cuda.empty_cache()
                        if verbose:
                            print(f"warmup {case} {time.perf_counter() - start:.1f}s", flush=True)
            torch.cuda.synchronize(tdev)
        finally:
            np.random.set_state(np_state)
    return {"device": str(dev), "fits": fits, "skipped": skipped, "seconds": round(time.perf_counter() - start, 2)}
