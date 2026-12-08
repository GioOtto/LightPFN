"""Nominal-interaction prior (version 1, 2026-11-11): labels made of interactions between categorical columns.

Motivation: LightPFN 1.5 matches default CatBoost on tables whose structure is a set of
interactions between nominal features only up to about 2000 rows, then stops improving (synthetic probe: 8 times
CatBoost's excess error at 16000 rows; in_vehicle_coupon, connect-4, adult). Graph v4 has categorical columns
whose effect is smooth (quantized continuous nodes), rule v1 has thresholds on numerical columns, and the
target statistics of the categorical adapter cover main effects only.

A task:
  features  one graph-v4 draft (the dependence structure of the columns is the graph prior's); a random share of
            its columns becomes nominal through `quantize_column` (Zipf bin sizes, permuted codes: no order),
            in addition to the columns the graph prior already made categorical
  logits    sum of weighted terms; each term is a table of independent N(0, 1) effects per class over the joint
            levels of two (sometimes three) columns, nominal ones or numerical ones cut at a few quantiles;
            plus weaker main effects (per level, or linear for numerical columns) and a class bias
  labels    one categorical draw from softmax(logits): the scale of the logits sets the label noise
A draft is rejected when a class has fewer than two rows or when knowing the true probabilities gains less than
CONFIG["min_bayes_gain"] accuracy over the majority class.

The task dict has the fields of a rule task without the rule oracle, plus `nominal_meta` (structure and
diagnostics; the effect tables are not stored).
"""
import math

import numpy as np

from lightpfn.prior.v4 import quantize_column

CONFIG = dict(
    version=1,
    nominal_share=[0.4, 1.0],  # target share of nominal columns (at least two when the table has two columns)
    levels=[2, 12], many_levels_probability=0.1, many_levels=[13, 32], level_zipf=[0.0, 1.2],
    terms=[1, 6], order3_probability=0.2, max_cells=256,
    numeric_partner_probability=0.25, numeric_bins=[2, 5],
    main_effects=[0, 4], main_weight=[0.0, 0.5],
    logit_scale=[1.0, 4.0], bias_scale=[0.0, 1.5],
    min_bayes_gain=0.05,
)


def _levels(column):
    """Integer level index of every row and the number of levels."""
    values, codes = np.unique(column, return_inverse=True)
    return codes.astype(np.int64), len(values)


def _make_nominal(rng, X, cat):
    """Turn numerical columns into nominal ones (in place) until the target share is reached."""
    d = X.shape[1]
    target = max(min(d, 2), math.ceil(float(rng.uniform(*CONFIG["nominal_share"])) * d))
    numeric = [j for j in rng.permutation(d) if not cat[j]]
    for j in numeric:
        if int(cat.sum()) >= target:
            break
        if rng.random() < CONFIG["many_levels_probability"]:
            k = int(rng.integers(CONFIG["many_levels"][0], CONFIG["many_levels"][1] + 1))
        else:
            k = int(rng.integers(CONFIG["levels"][0], CONFIG["levels"][1] + 1))
        column = quantize_column(rng, X[:, j], k, float(rng.uniform(*CONFIG["level_zipf"])))
        if len(np.unique(column)) < 2:
            continue
        X[:, j] = column.astype(np.float16)
        cat[j] = True


def _participant(rng, X, cat, j):
    """Level index and level count of column j inside a term: its own levels when nominal, quantile bins when
    numerical (None when the column cannot be cut)."""
    if cat[j]:
        return _levels(X[:, j])
    column = X[:, j].astype(np.float64)
    bins = int(rng.integers(CONFIG["numeric_bins"][0], CONFIG["numeric_bins"][1] + 1))
    cuts = np.unique(np.quantile(column, np.arange(1, bins) / bins, method="inverted_cdf"))
    cuts = cuts[cuts < column.max()]
    if not len(cuts):
        return None
    codes = np.searchsorted(cuts, column, side="left")
    _, codes = np.unique(codes, return_inverse=True)
    return codes.astype(np.int64), int(codes.max()) + 1


def _term(rng, X, cat, C):
    """One interaction term: (n, C) effects, its columns and its number of cells; None when no valid choice."""
    d = X.shape[1]
    nominal = np.flatnonzero(cat)
    order = min(3 if rng.random() < CONFIG["order3_probability"] else 2, d)
    columns = []
    for _ in range(order):
        numeric_ok = len(columns) > 0 and rng.random() < CONFIG["numeric_partner_probability"]
        pool = [j for j in (range(d) if numeric_ok else nominal) if j not in columns]
        if not pool:
            pool = [j for j in range(d) if j not in columns]
        if not pool:
            break
        columns.append(int(rng.choice(pool)))
    parts = [_participant(rng, X, cat, j) for j in columns]
    if any(p is None for p in parts):
        return None
    # Keep the table learnable: drop the last column while the joint table has too many cells.
    while len(parts) > 1 and math.prod(k for _, k in parts) > CONFIG["max_cells"]:
        parts.pop()
        columns.pop()
    cell, cells = np.zeros(len(X), dtype=np.int64), 1
    for codes, k in parts:
        cell = cell * k + codes
        cells *= k
    table = rng.normal(size=(cells, C))
    return table[cell], columns, cells


def _main_effect(rng, X, cat, C, j):
    if cat[j]:
        codes, k = _levels(X[:, j])
        return rng.normal(size=(k, C))[codes]
    column = X[:, j].astype(np.float64)
    z = (column - column.mean()) / (column.std() + 1e-12)
    return np.clip(z, -5, 5)[:, None] * rng.normal(size=C)[None]


def _standardize(effects):
    effects = effects - effects.mean(0, keepdims=True)
    return effects / (effects.std() + 1e-12)


def nominal_labels(rng, X, cat, C):
    """Labels and metadata for features X (n, d) with nominal mask cat, or None when no valid mechanism was drawn."""
    n, d = X.shape
    n_terms = int(rng.integers(CONFIG["terms"][0], CONFIG["terms"][1] + 1))
    weights = rng.gamma(2.0, 1.0, n_terms)
    interaction = np.zeros((n, C))
    term_columns, term_cells = [], []
    for w in weights:
        term = _term(rng, X, cat, C)
        if term is None:
            return None
        effects, columns, cells = term
        interaction += w * _standardize(effects)
        term_columns.append(columns)
        term_cells.append(cells)
    logits = _standardize(interaction)
    n_main = min(d, int(rng.integers(CONFIG["main_effects"][0], CONFIG["main_effects"][1] + 1)))
    main_weight = float(rng.uniform(*CONFIG["main_weight"])) if n_main else 0.0
    main_columns = rng.choice(d, n_main, replace=False).tolist() if n_main else []
    if n_main:
        main = sum(_standardize(_main_effect(rng, X, cat, C, j)) for j in main_columns)
        logits = logits + main_weight * _standardize(main)
    scale = float(rng.uniform(*CONFIG["logit_scale"]))
    bias_scale = float(rng.uniform(*CONFIG["bias_scale"]))
    logits = scale * _standardize(logits) + bias_scale * rng.normal(size=C)[None]
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    y = np.minimum((rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(1), C - 1)
    counts = np.bincount(y, minlength=C)
    if counts.min() < 2:
        return None
    bayes = float(np.mean(p.argmax(1) == y))
    majority = float(counts.max() / n)
    if bayes - majority < CONFIG["min_bayes_gain"]:
        return None
    meta = dict(n_classes=C, term_columns=term_columns, term_cells=term_cells, term_weights=weights.tolist(),
                main_columns=[int(j) for j in main_columns], main_weight=main_weight, logit_scale=scale,
                bias_scale=bias_scale, bayes_accuracy=bayes, majority=majority,
                nominal_columns=int(cat.sum()), max_levels=int(max(_levels(X[:, j])[1] for j in np.flatnonzero(cat))))
    return y.astype(np.uint8), meta


def generate_nominal_task(spec):
    from lightpfn.prior import generate as g
    n, d, C = (spec[k] for k in ("n_rows", "n_features", "n_classes"))
    if (any(not isinstance(v, (int, np.integer)) for v in (n, d, C))
            or not 1 <= d <= np.iinfo(np.int16).max or not 2 <= C <= g.MAX_CLASSES or n < 2 * C):
        raise ValueError("invalid task specification")
    rng = g._seed_task(spec["seed"])
    for draft in range(1, g.MAX_TASK_DRAFTS + 1):
        X, _, info = g._graph_dataset(spec, n)
        # The graph target is discarded, as in the rule prior.
        if X.shape != (n, d) or not np.isfinite(X).all() or np.max(np.abs(X)) > g.MAX_ABS_X:
            continue
        X = X.astype(np.float16)
        keep = X.min(0) != X.max(0)
        X, cat = X[:, keep], info["cat_mask"][keep].copy()
        if not X.shape[1]:
            continue
        _make_nominal(rng, X, cat)
        if not cat.any() or np.any(X.min(0) == X.max(0)):
            continue
        out = nominal_labels(rng, X, cat, C)
        if out is None:
            continue
        y, meta = out
        return dict(X=X, y=y, n_features=d, resampled=False, resample_requested=False, rejected=0,
                    invalid=draft - 1, drafts=draft, filter_checks=0, cat_mask=cat, nominal_meta=meta,
                    unclipped_mode=info["unclipped_mode"], trivial_rejected=0, balance_rejected=0,
                    oob_auc=float("nan"))
    raise RuntimeError(f"nominal mechanism retries exhausted: {spec}")
