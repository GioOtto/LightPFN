"""Smooth low-noise prior (version 1, 2026-11-13): nearly deterministic labels from smooth, mostly oblique functions.

This prior targets low-label-noise tasks with smooth oblique decision boundaries. It retains nearly deterministic
tasks that the graph prior's ExtraTrees acceptance filter can discard.

A task:
  features   one graph-v4 draft (its columns, marginals, categorical columns and dependence), as in the nominal and
             rule priors; the graph target is discarded
  drivers    2-8 numerical columns (1 when only one exists), robustly standardized: (x - median) / scale, clipped
  signal     a weighted sum of 1-3 components on the drivers: oblique linear, oblique quadratic (with a linear part),
             oblique sine, additive sines, a low-rank quadratic form, or a product of two projections
  labels     binary: the signal plus a small Gaussian noise, cut at a random quantile; multiclass: cuts at random
             quantiles of the signal (ordinal) or the argmax of C independent signals (each with small noise)
  noise      none with probability CONFIG["noise_free_probability"], else a log-uniform fraction of the signal's
             standard deviation (CONFIG["noise"]): the label noise is small by construction
No ExtraTrees filter (easy tasks are kept); a draft is rejected only when a class has fewer than two rows.
The task dict has the fields of a nominal task, with `smooth_meta` (structure and noise; weights are not stored).
"""
import math

import numpy as np

CONFIG = dict(
    version=1,
    drivers=[2, 8],
    components=[1, 3],
    kinds=["linear", "quadratic", "sine", "additive_sine", "quadratic_form", "product"],
    kind_probabilities=[0.25, 0.2, 0.2, 0.15, 0.1, 0.1],
    sine_frequency=[0.5, 2.0], additive_frequency=[0.5, 2.0], quadratic_linear=[0.0, 1.0],
    form_rank=[1, 3],
    clip=4.0,
    noise_free_probability=0.3, noise=[0.005, 0.1],
    cut_quantile=[0.25, 0.75], ordinal_probability=0.5, dirichlet_alpha=5.0,
)


def _standardize_columns(X):
    """Median/IQR scaling with a std fallback, clipped: smooth functions see comparable scales across columns."""
    Z = X.astype(np.float64)
    med = np.median(Z, 0)
    q75, q25 = np.percentile(Z, [75, 25], 0)
    scale = (q75 - q25) / 1.349
    std = Z.std(0)
    scale = np.where(scale > 1e-9, scale, np.where(std > 1e-9, std, 1.0))
    return np.clip((Z - med) / scale, -CONFIG["clip"], CONFIG["clip"])


def _unit(rng, k):
    v = rng.normal(size=k)
    return v / (np.linalg.norm(v) + 1e-12)


def _component(rng, Z, kind):
    """One smooth function of the driver block Z (n, k), standardized to mean 0 and std 1."""
    n, k = Z.shape
    if kind == "linear":
        f = Z @ _unit(rng, k)
    elif kind == "quadratic":
        f = (Z @ _unit(rng, k)) ** 2 + float(rng.uniform(*CONFIG["quadratic_linear"])) * (Z @ _unit(rng, k))
    elif kind == "sine":
        w = float(np.exp(rng.uniform(*np.log(CONFIG["sine_frequency"]))))
        f = np.sin(w * (Z @ _unit(rng, k)) + rng.uniform(0, 2 * np.pi))
    elif kind == "additive_sine":
        w = np.exp(rng.uniform(*np.log(CONFIG["additive_frequency"]), size=k))
        f = (rng.normal(size=k) * np.sin(w * Z + rng.uniform(0, 2 * np.pi, size=k))).sum(1)
    elif kind == "quadratic_form":
        r = min(k, int(rng.integers(CONFIG["form_rank"][0], CONFIG["form_rank"][1] + 1)))
        U = np.stack([_unit(rng, k) for _ in range(r)], 1)
        f = ((Z @ U) ** 2 * rng.normal(size=r)).sum(1)
    elif kind == "product":
        f = (Z @ _unit(rng, k)) * (Z @ _unit(rng, k))
    else:
        raise ValueError(kind)
    s = f.std()
    return None if not np.isfinite(s) or s < 1e-9 else (f - f.mean()) / s


def _signal(rng, Z):
    """A weighted sum of components and their kinds, or None when a component is constant."""
    n_comp = int(rng.integers(CONFIG["components"][0], CONFIG["components"][1] + 1))
    kinds = [str(k) for k in rng.choice(CONFIG["kinds"], n_comp, p=CONFIG["kind_probabilities"])]
    weights = rng.dirichlet(np.ones(n_comp)) if n_comp > 1 else np.ones(1)
    f = np.zeros(len(Z))
    for w, kind in zip(weights, kinds):
        c = _component(rng, Z, kind)
        if c is None:
            return None
        f += w * c
    s = f.std()
    return None if s < 1e-9 else ((f - f.mean()) / s, kinds, weights.tolist())


def smooth_labels(rng, X, cat, C):
    """Labels and metadata for features X (n, d) with categorical mask cat, or None when no valid draw."""
    n, d = X.shape
    numeric = np.flatnonzero(~cat)
    numeric = numeric[[len(np.unique(X[:, j])) >= 8 for j in numeric]] if len(numeric) else numeric
    if not len(numeric):
        return None
    k = min(len(numeric), int(rng.integers(CONFIG["drivers"][0], CONFIG["drivers"][1] + 1)))
    drivers = sorted(int(j) for j in rng.choice(numeric, k, replace=False))
    Z = _standardize_columns(X[:, drivers])
    noise_free = bool(rng.random() < CONFIG["noise_free_probability"])
    sigma = 0.0 if noise_free else float(np.exp(rng.uniform(*np.log(CONFIG["noise"]))))
    ordinal = C == 2 or bool(rng.random() < CONFIG["ordinal_probability"])
    if ordinal:
        out = _signal(rng, Z)
        if out is None:
            return None
        f, kinds, weights = out
        g = f + sigma * rng.normal(size=n)
        if C == 2:
            q = np.array([rng.uniform(*CONFIG["cut_quantile"])])
        else:
            p = rng.dirichlet(np.full(C, CONFIG["dirichlet_alpha"]))
            q = np.cumsum(p)[:-1]
        cuts = np.quantile(g, q)
        y = np.searchsorted(cuts, g, side="right")
        clean = np.searchsorted(cuts, f, side="right")
    else:
        signals, kinds, weights = [], [], []
        for _ in range(C):
            out = _signal(rng, Z)
            if out is None:
                return None
            signals.append(out[0]); kinds.append(out[1]); weights.append(out[2])
        F = np.stack(signals, 1) + rng.normal(size=C)[None] * 0.5  # class offsets keep the shares uneven
        G = F + sigma * rng.normal(size=F.shape)
        y, clean = G.argmax(1), F.argmax(1)
    y = y.astype(np.int64)
    counts = np.bincount(y, minlength=C)
    if len(counts) != C or counts.min() < 2:
        return None
    meta = dict(n_classes=C, drivers=drivers, kinds=kinds, weights=weights, ordinal=ordinal,
                noise_sigma=sigma, noise_free=noise_free, flip_rate=float(np.mean(y != clean)),
                majority=float(counts.max() / n))
    return y.astype(np.uint8), meta


def generate_smooth_task(spec):
    from lightpfn.prior import generate as g
    n, d, C = (spec[k] for k in ("n_rows", "n_features", "n_classes"))
    if (any(not isinstance(v, (int, np.integer)) for v in (n, d, C))
            or not 1 <= d <= np.iinfo(np.int16).max or not 2 <= C <= g.MAX_CLASSES or n < 2 * C):
        raise ValueError("invalid task specification")
    rng = g._seed_task(spec["seed"])
    for draft in range(1, g.MAX_TASK_DRAFTS + 1):
        X, _, info = g._graph_dataset(spec, n)
        # The graph target is discarded, as in the rule and nominal priors.
        if X.shape != (n, d) or not np.isfinite(X).all() or np.max(np.abs(X)) > g.MAX_ABS_X:
            continue
        X = X.astype(np.float16)
        keep = X.min(0) != X.max(0)
        X, cat = X[:, keep], info["cat_mask"][keep].copy()
        if not X.shape[1]:
            continue
        out = smooth_labels(rng, X, cat, C)
        if out is None:
            continue
        y, meta = out
        return dict(X=X, y=y, n_features=d, resampled=False, resample_requested=False, rejected=0,
                    invalid=draft - 1, drafts=draft, filter_checks=0, cat_mask=cat, smooth_meta=meta,
                    unclipped_mode=info["unclipped_mode"], trivial_rejected=0, balance_rejected=0,
                    oob_auc=float("nan"))
    raise RuntimeError(f"smooth mechanism retries exhausted: {spec}")
