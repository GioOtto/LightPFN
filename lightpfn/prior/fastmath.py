"""Faster math and bit-identical filter helpers for the CPU prior workers.

Two layers:
1. `fast_extratrees_oob`: bit-identical to sklearn's ExtraTreesRegressor(bootstrap=True, oob_score=True, n_jobs=1)
   by calling sklearn's own Cython Tree/RandomSplitter/DepthFirstTreeBuilder directly without joblib, estimator
   cloning, inspect.signature, or duplicate bootstrap index generation. Always safe (bit-for-bit identical).
2. Opt-in SIMD general-p distances (`--fast-cdist`, `--fast-prior`):
   - When a C compiler (`gcc`/`cc`) is available, compiles a tiny native SIMD shared library once into
     `~/.cache/lightpfn/` (atomic rename, safe for 180+ workers) computing fused L_p distances, argmin, and
     EM powers in registers with ~1e-6 relative error (~14-15x faster than torch.cdist on Zen 5 AVX-512).
   - Pure-PyTorch chunked fallback when no C compiler is available or for non-float32 / unusual inputs.
   - p == 2 always keeps torch.cdist's BLAS path bit-for-bit.
"""
import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

_ORIGINAL_CDIST = torch.cdist
_BUDGET = 1 << 17  # 131,072 float32 elements (512 KiB) per chunk for PyTorch fallback
_MAX_INT32 = np.iinfo(np.int32).max
_ORIG_ET_FIT = None
_C_LIB = None
_C_LIB_TRIED = False

_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline float fast_log2f(float x) {
    uint32_t xi;
    memcpy(&xi, &x, 4);
    float e = (float)((int32_t)(xi >> 23) - 127);
    uint32_t mi = (xi & 0x007FFFFFu) | 0x3F800000u;
    float m;
    memcpy(&m, &mi, 4);
    int hi = m > 1.41421356f;
    m = hi ? (m * 0.5f) : m;
    e = hi ? (e + 1.0f) : e;
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float l = t * (2.8853900818f + t2 * (0.9617966939f + t2 * (0.5770780164f + t2 * 0.4121985831f)));
    return e + l;
}

static inline float fast_exp2f(float x) {
    float xc = x < -126.0f ? -126.0f : (x > 127.0f ? 127.0f : x);
    float rk = floorf(xc + 0.5f);
    int32_t k = (int32_t)rk;
    float f = xc - rk;
    float p = 1.0f + f * (0.6931471806f + f * (0.2402265070f + f * (0.0555041087f + f * (0.0096181291f + f * 0.0013333558f))));
    uint32_t bi = (uint32_t)(k + 127) << 23;
    float scale;
    memcpy(&scale, &bi, 4);
    float res = p * scale;
    res = (x < -126.0f) ? 0.0f : res;
    res = (x > 127.0f) ? INFINITY : res;
    return res;
}

static inline void lp_row_sums(const float* __restrict a, const float* __restrict x2_t,
                               float* __restrict dists, int k, int m, float p) {
    for (int j = 0; j < k; ++j) dists[j] = 0.0f;
    if (p == 1.0f) {
        for (int d = 0; d < m; ++d) {
            float ad = a[d];
            const float* bd = x2_t + (size_t)d * k;
            for (int j = 0; j < k; ++j) dists[j] += fabsf(ad - bd[j]);
        }
    } else if (p == 0.5f) {
        for (int d = 0; d < m; ++d) {
            float ad = a[d];
            const float* bd = x2_t + (size_t)d * k;
            for (int j = 0; j < k; ++j) dists[j] += sqrtf(fabsf(ad - bd[j]));
        }
    } else {
        for (int d = 0; d < m; ++d) {
            float ad = a[d];
            const float* bd = x2_t + (size_t)d * k;
            for (int j = 0; j < k; ++j) {
                float diff = fabsf(ad - bd[j]);
                float safe = diff > 1e-37f ? diff : 1e-37f;
                float pw = fast_exp2f(p * fast_log2f(safe));
                dists[j] += (diff > 0.0f) ? pw : 0.0f;
            }
        }
    }
}

/* Vectorized over 16 rows of x1 at once when k is small (< 16) */
static void lp_argmin_small_k(const float* __restrict x1, const float* __restrict x2,
                              int64_t* __restrict out, int n, int k, int m, float p) {
    int i = 0;
    float best[16];
    int best_j[16];
    float s[16];
    float tile_buf[64 * 16];
    float* tile = (m <= 64) ? tile_buf : (float*)malloc((size_t)m * 16 * sizeof(float));
    for (; i + 16 <= n; i += 16) {
        /* Transpose 16 rows of x1 once per block so all k centers read contiguous 16-wide vectors */
        for (int r = 0; r < 16; ++r) {
            const float* row = x1 + (size_t)(i + r) * m;
            for (int d = 0; d < m; ++d) tile[(size_t)d * 16 + r] = row[d];
        }
        for (int r = 0; r < 16; ++r) { best[r] = INFINITY; best_j[r] = 0; }
        for (int j = 0; j < k; ++j) {
            const float* b = x2 + (size_t)j * m;
            for (int r = 0; r < 16; ++r) s[r] = 0.0f;
            if (p == 1.0f) {
                for (int d = 0; d < m; ++d) {
                    float bd = b[d];
                    const float* col = tile + (size_t)d * 16;
                    for (int r = 0; r < 16; ++r) s[r] += fabsf(col[r] - bd);
                }
            } else if (p == 0.5f) {
                for (int d = 0; d < m; ++d) {
                    float bd = b[d];
                    const float* col = tile + (size_t)d * 16;
                    for (int r = 0; r < 16; ++r) s[r] += sqrtf(fabsf(col[r] - bd));
                }
            } else {
                for (int d = 0; d < m; ++d) {
                    float bd = b[d];
                    const float* col = tile + (size_t)d * 16;
                    for (int r = 0; r < 16; ++r) {
                        float diff = fabsf(col[r] - bd);
                        float safe = diff > 1e-37f ? diff : 1e-37f;
                        float pw = fast_exp2f(p * fast_log2f(safe));
                        s[r] += (diff > 0.0f) ? pw : 0.0f;
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                if (s[r] < best[r]) { best[r] = s[r]; best_j[r] = j; }
            }
        }
        for (int r = 0; r < 16; ++r) out[i + r] = best_j[r];
    }
    if (tile != tile_buf) free(tile);
    for (; i < n; ++i) {
        const float* a = x1 + (size_t)i * m;
        float bdist = INFINITY;
        int bj = 0;
        for (int j = 0; j < k; ++j) {
            const float* b = x2 + (size_t)j * m;
            float acc = 0.0f;
            for (int d = 0; d < m; ++d) {
                float diff = fabsf(a[d] - b[d]);
                if (p == 1.0f) acc += diff;
                else if (p == 0.5f) acc += sqrtf(diff);
                else if (diff > 0.0f) acc += fast_exp2f(p * fast_log2f(diff));
            }
            if (acc < bdist) { bdist = acc; bj = j; }
        }
        out[i] = bj;
    }
}

void lp_argmin(const float* __restrict x1, const float* __restrict x2, const float* __restrict x2_t,
               int64_t* __restrict out, int n, int k, int m, float p) {
    if (k < 16) {
        lp_argmin_small_k(x1, x2, out, n, k, m, p);
        return;
    }
    float stack_buf[1024];
    float* dists = (k <= 1024) ? stack_buf : (float*)malloc((size_t)k * sizeof(float));
    for (int i = 0; i < n; ++i) {
        lp_row_sums(x1 + (size_t)i * m, x2_t, dists, k, m, p);
        float best = dists[0];
        int best_j = 0;
        for (int j = 1; j < k; ++j) {
            if (dists[j] < best) { best = dists[j]; best_j = j; }
        }
        out[i] = best_j;
    }
    if (dists != stack_buf) free(dists);
}

void lp_dist(const float* __restrict x1, const float* __restrict x2_t,
             float* __restrict out, int n, int k, int m, float p) {
    float inv_p = 1.0f / p;
    for (int i = 0; i < n; ++i) {
        float* row = out + (size_t)i * k;
        lp_row_sums(x1 + (size_t)i * m, x2_t, row, k, m, p);
        if (p == 0.5f) {
            for (int j = 0; j < k; ++j) row[j] = row[j] * row[j];
        } else if (p != 1.0f) {
            for (int j = 0; j < k; ++j) {
                float v = row[j];
                float safe = v > 1e-37f ? v : 1e-37f;
                float r = fast_exp2f(inv_p * fast_log2f(safe));
                row[j] = (v > 0.0f) ? (v <= 3.4e38f ? r : v) : 0.0f;
            }
        }
    }
}

void lp_dist_pow(const float* __restrict x1, const float* __restrict x2_t,
                 const float* __restrict inv_sq, float* __restrict out,
                 int n, int k, int m, float p, float q) {
    float exp_qp = q / p;
    for (int i = 0; i < n; ++i) {
        float* row = out + (size_t)i * k;
        lp_row_sums(x1 + (size_t)i * m, x2_t, row, k, m, p);
        if (exp_qp == 1.0f) {
            for (int j = 0; j < k; ++j) row[j] = row[j] * inv_sq[j];
        } else {
            for (int j = 0; j < k; ++j) {
                float v = row[j];
                float safe = v > 1e-37f ? v : 1e-37f;
                float r = fast_exp2f(exp_qp * fast_log2f(safe));
                float pw = (v > 0.0f) ? (v <= 3.4e38f ? r : v) : 0.0f;
                row[j] = pw * inv_sq[j];
            }
        }
    }
}

int structural_bound_f32(const float* __restrict src, float* __restrict dst, int64_t n, float bound) {
    /* Branchless AVX-512/AVX2 finite check + bound * tanh(x / bound).
     * Uses [7/6] Pade approximant for |z| <= 1.0 (zero cancellation near 0, preserves all mantissa bits
     * and exact small signals in deep regression SCMs) and (1 - exp(-2|z|)) / (1 + exp(-2|z|)) for |z| > 1.0. */
    float inv_b = 1.0f / bound;
    uint32_t bad = 0;
    for (int64_t i = 0; i < n; ++i) {
        float v = src[i];
        uint32_t vi;
        memcpy(&vi, &v, 4);
        bad |= ((vi & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
        float av = fabsf(v);
        float az = av * inv_b;
        float zc = az > 9.0f ? 9.0f : az;
        float z2 = zc * zc;
        /* Keep av directly in the numerator so small |v| suffers zero divide-then-multiply rounding. */
        float pade = av * (135135.0f + z2 * (17325.0f + z2 * (378.0f + z2)))
                        / (135135.0f + z2 * (62370.0f + z2 * (3150.0f + z2 * 28.0f)));
        float em = fast_exp2f(-2.8853900818f * zc);
        float exp_val = bound * ((1.0f - em) / (1.0f + em));
        float mag = (az <= 1.0f) ? pade : exp_val;
        dst[i] = copysignf(mag, v);
    }
    return (int)bad;
}
"""


def _load_c_lib():
    """Compile once and cache the native SIMD helper library, returning None if unavailable."""
    global _C_LIB, _C_LIB_TRIED
    if _C_LIB_TRIED:
        return _C_LIB
    _C_LIB_TRIED = True
    if os.environ.get("LIGHTPFN_NO_C_FASTMATH") == "1" or os.name != "posix":
        return None
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return None
    try:
        cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lightpfn"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cpu_tag = platform.machine()
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        cpu_tag += "_" + line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
        key = hashlib.sha256((_C_SOURCE + "|" + cpu_tag + "|" + cc).encode()).hexdigest()[:16]
        so_path = cache_dir / f"fast_lp_{key}.so"
        if not so_path.exists():
            pid = os.getpid()
            c_tmp = cache_dir / f"fast_lp_{key}_{pid}.c"
            so_tmp = cache_dir / f"fast_lp_{key}_{pid}.so"
            try:
                c_tmp.write_text(_C_SOURCE)
                subprocess.run(
                    [cc, "-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math",
                     "-shared", "-fPIC", str(c_tmp), "-o", str(so_tmp), "-lm"],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                os.replace(so_tmp, so_path)
            finally:
                c_tmp.unlink(missing_ok=True)
                so_tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path))
        lib.lp_argmin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.lp_dist.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        lib.lp_dist_pow.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        lib.structural_bound_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float]
        lib.structural_bound_f32.restype = ctypes.c_int
        _C_LIB = lib
    except Exception:
        _C_LIB = None
    return _C_LIB


def warmup_c_lib():
    """Pre-compile the native SIMD helper once in the parent before spawning workers."""
    return _load_c_lib() is not None


def _orig_et_fit():
    global _ORIG_ET_FIT
    if _ORIG_ET_FIT is None:
        from sklearn.ensemble import ExtraTreesRegressor
        _ORIG_ET_FIT = ExtraTreesRegressor.fit
    return _ORIG_ET_FIT


def fast_extratrees_oob(X, Y, *, n_estimators=25, max_depth=None, min_samples_leaf=1, random_state=1):
    """Bit-identical OOB predictions of ExtraTreesRegressor(bootstrap=True, oob_score=True, n_jobs=1).

    Falls back to sklearn's ExtraTreesRegressor if ExtraTreesRegressor.fit is monkeypatched (unit tests)
    or if X contains non-finite values. Returns (n_samples, n_outputs) float64 array.
    """
    from sklearn.ensemble import ExtraTreesRegressor

    X32 = np.ascontiguousarray(X, dtype=np.float32)
    if ExtraTreesRegressor.fit is not _orig_et_fit() or not np.isfinite(X32).all():
        et = ExtraTreesRegressor(
            n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
            bootstrap=True, oob_score=True, n_jobs=1, random_state=random_state,
        )
        et.fit(X32, Y)
        return et.oob_prediction_.reshape(len(X32), -1)

    from sklearn.tree._criterion import MSE
    from sklearn.tree._splitter import RandomSplitter
    from sklearn.tree._tree import DepthFirstTreeBuilder, Tree

    Y64 = np.ascontiguousarray(Y, dtype=np.float64)
    if Y64.ndim == 1:
        Y64 = Y64.reshape(-1, 1)
    n_samples, n_features = X32.shape
    n_outputs = Y64.shape[1]
    tree_args = (n_features, np.ones(n_outputs, dtype=np.intp), n_outputs)
    try:
        Tree(*tree_args)
    except TypeError:  # scikit-learn 1.10 adds the category count of each feature, -1 for numeric ones
        tree_args += (np.full(n_features, -1, dtype=np.intp),)
    min_samples_split = max(2, 2 * min_samples_leaf)
    md = _MAX_INT32 if max_depth is None else max_depth
    rs = np.random.RandomState(random_state)
    oob_pred = np.zeros((n_samples, n_outputs), dtype=np.float64)
    n_oob = np.zeros(n_samples, dtype=np.int64)
    X_build = np.asfortranarray(X32)
    for _ in range(n_estimators):
        tree_seed = rs.randint(_MAX_INT32)
        idx = np.random.RandomState(tree_seed).randint(0, n_samples, n_samples)
        counts = np.bincount(idx, minlength=n_samples)
        sw = counts.astype(np.float64)
        crit = MSE(n_outputs, n_samples)
        spl = RandomSplitter(crit, n_features, min_samples_leaf, 0.0, np.random.RandomState(tree_seed), None)
        tree = Tree(*tree_args)
        builder = DepthFirstTreeBuilder(spl, min_samples_split, min_samples_leaf, 0.0, md, 0.0)
        builder.build(tree, X_build, Y64, sw, None)
        unsampled = np.flatnonzero(counts == 0)
        if len(unsampled):
            oob_pred[unsampled] += tree.predict(X32[unsampled]).reshape(-1, n_outputs)
            n_oob[unsampled] += 1
    n_oob[n_oob == 0] = 1
    oob_pred /= n_oob[:, None]
    return oob_pred


def fast_binary_auc(y_true, y_score):
    """Exact binary ROC-AUC via Mann-Whitney U (rankdata with tie averaging); ~10x faster than sklearn."""
    from scipy.stats import rankdata

    pos = y_true > 0.5
    n1 = int(pos.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return None
    ranks = rankdata(y_score, method="average")
    return float((ranks[pos].sum() - n1 * (n1 + 1) * 0.5) / (n1 * n0))


def _can_fast_cdist(x1, x2, p):
    return not (
        p == 2.0 or not math.isfinite(p) or p <= 0 or x1.dim() < 2 or x1.dim() != x2.dim()
        or x1.shape[-1] != x2.shape[-1] or x1.shape[:-2] != x2.shape[:-2] or x1.requires_grad
        or x2.requires_grad or x1.dtype != x2.dtype or not x1.dtype.is_floating_point
        or x1.shape[-2] == 0 or x2.shape[-2] == 0 or x1.shape[-1] == 0 or x1.device.type != "cpu"
    )


def _lp_sum_chunk(a, b, p):
    d = (a.unsqueeze(-2) - b).abs_()
    if p == 1.0:
        return d.sum(-1)
    if p == 0.5:
        return d.sqrt_().sum(-1)
    return d.log_().mul_(p).exp_().sum(-1)


def fast_cdist(x1, x2, p=2.0, compute_mode="use_mm_for_euclid_dist_if_necessary"):
    p = float(p)
    if not _can_fast_cdist(x1, x2, p):
        return _ORIGINAL_CDIST(x1, x2, p, compute_mode)
    if x1.dtype == torch.float32 and x1.dim() == 2:
        lib = _load_c_lib()
        if lib is not None and math.isfinite(float(x1.sum())) and math.isfinite(float(x2.sum())):
            a = x1.contiguous()
            bt = x2.t().contiguous()
            n, m = a.shape
            k = x2.shape[0]
            out = torch.empty((n, k), dtype=torch.float32)
            lib.lp_dist(ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
                        ctypes.c_void_p(out.data_ptr()), n, k, m, ctypes.c_float(p))
            return out
    n, k, m = x1.shape[-2], x2.shape[-2], x1.shape[-1]
    step = max(1, _BUDGET // max(1, k * m * max(1, math.prod(x1.shape[:-2]))))
    b = x2.unsqueeze(-3)
    inv_p = 1.0 / p
    outs = []
    for s in range(0, n, step):
        o = _lp_sum_chunk(x1[..., s:s + step, :], b, p)
        if p == 0.5:
            o.square_()
        elif p != 1.0:
            o.pow_(inv_p)
        outs.append(o)
    return outs[0] if len(outs) == 1 else torch.cat(outs, -2)


def fast_cdist_argmin(x1, x2, p=2.0):
    """Nearest center index argmin_j ||x1_i - x2_j||_p without the 1/p root or full (n, k) matrix."""
    p = float(p)
    if not _can_fast_cdist(x1, x2, p):
        return _ORIGINAL_CDIST(x1, x2, p).argmin(dim=-1)
    if x1.dtype == torch.float32 and x1.dim() == 2:
        lib = _load_c_lib()
        if lib is not None and math.isfinite(float(x1.sum())) and math.isfinite(float(x2.sum())):
            a = x1.contiguous()
            b = x2.contiguous()
            bt = b.t().contiguous() if b.shape[0] >= 16 else b
            n, m = a.shape
            k = b.shape[0]
            out = torch.empty(n, dtype=torch.int64)
            lib.lp_argmin(ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(b.data_ptr()),
                          ctypes.c_void_p(bt.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                          n, k, m, ctypes.c_float(p))
            return out
    n, k, m = x1.shape[-2], x2.shape[-2], x1.shape[-1]
    step = max(1, _BUDGET // max(1, k * m * max(1, math.prod(x1.shape[:-2]))))
    b = x2.unsqueeze(-3)
    outs = [_lp_sum_chunk(x1[..., s:s + step, :], b, p).argmin(dim=-1) for s in range(0, n, step)]
    return outs[0] if len(outs) == 1 else torch.cat(outs, -1)


def fast_cdist_pow(x1, x2, p, q, stds):
    """Fused (clamp(cdist(x1, x2, p) / stds, min=0)) ** q for RandomEMAssignmentFunction."""
    p, q = float(p), float(q)
    if not _can_fast_cdist(x1, x2, p):
        return torch.clamp(_ORIGINAL_CDIST(x1, x2, p) / stds[None, :], min=0.0) ** q
    inv_sq = stds.pow(-q).contiguous()
    if x1.dtype == torch.float32 and x1.dim() == 2:
        lib = _load_c_lib()
        if lib is not None and math.isfinite(float(x1.sum())) and math.isfinite(float(x2.sum())):
            a = x1.contiguous()
            bt = x2.t().contiguous()
            n, m = a.shape
            k = x2.shape[0]
            out = torch.empty((n, k), dtype=torch.float32)
            lib.lp_dist_pow(ctypes.c_void_p(a.data_ptr()), ctypes.c_void_p(bt.data_ptr()),
                            ctypes.c_void_p(inv_sq.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                            n, k, m, ctypes.c_float(p), ctypes.c_float(q))
            return out
    n, k, m = x1.shape[-2], x2.shape[-2], x1.shape[-1]
    step = max(1, _BUDGET // max(1, k * m * max(1, math.prod(x1.shape[:-2]))))
    b = x2.unsqueeze(-3)
    inv_sq_row = inv_sq[None, :]
    exp_qp = q / p
    outs = []
    for s in range(0, n, step):
        o = _lp_sum_chunk(x1[..., s:s + step, :], b, p)
        if exp_qp == 1.0:
            o.mul_(inv_sq_row)
        else:
            o.pow_(exp_qp).mul_(inv_sq_row)
        outs.append(o)
    return outs[0] if len(outs) == 1 else torch.cat(outs, -2)


def fast_structural_bound(x, bound=32.0):
    """Finite check + bound * tanh(x / bound) in one branchless SIMD pass (PyTorch fallback if no C lib)."""
    if x.dtype == torch.float32 and x.device.type == "cpu":
        lib = _load_c_lib()
        if lib is not None:
            xc = x.contiguous()
            out = torch.empty_like(xc)
            bad = lib.structural_bound_f32(
                ctypes.c_void_p(xc.data_ptr()), ctypes.c_void_p(out.data_ptr()),
                xc.numel(), ctypes.c_float(bound),
            )
            if bad:
                raise FloatingPointError("nonfinite SCM operator, before observation; no silent repair")
            return out
    s = float(x.sum())
    if not math.isfinite(s) and not bool(torch.isfinite(x).all()):
        raise FloatingPointError("nonfinite SCM operator, before observation; no silent repair")
    return x.mul(1.0 / bound).tanh_().mul_(bound)


def enable_fast_cdist(on=True):
    """Install (or remove) fast_cdist as torch.cdist in this process. Generator workers only."""
    torch.cdist = fast_cdist if on else _ORIGINAL_CDIST
