"""Prior v5: realism factors on top of graph v4, for classification and regression (CPU only).

The ideas come from the Kumo Tabular prior (NVIDIA sdm 0.3.0,
arXiv 2611.23001); the code is ours and differs where noted. No weights or outputs of other models are used.

Factors (opt-in, --v5-factors; each table draws each factor independently with its probability):
- corr:     correlated columns, either a rank-preserving Gaussian copula over random column blocks (marginals, ties and
            level frequencies are kept exactly; Kumo blends numeric values linearly and changes them), or 1-4 derived
            columns (weighted sums, ratios, products, near copies of numeric columns) placed in width freed before
            the base draw, so they add redundancy without removing information.
- coarsen:  some numeric columns reduced to 2-8 ordered levels (regular grid, equal-frequency bin means) or to
            deterministic counts with a long right tail. They stay numeric (ordered).
- relabel:  a new target computed from 1-4 observed columns, applied LAST, on the exported representation (float16
            classification pools, float32 regression pools), so it is an exact function of the stored features (Kumo
            relabels before coarsening). Categorical inputs act through per-level effects. Functions: oblique linear,
            small MLP, sum of oblivious trees (threshold structure), product. Classification keeps the base class
            counts exactly (exact cuts that never split tied scores, or rank jitter near the cuts); regression turns
            the score into the new SCM location, observed through the r2 channels.
- highcard: 1-3 numeric columns with >= 257 distinct values on the task rows recoded as nominal IDs with exactly K
            levels on the task rows (257 <= K <= min(1000, n_task/4)): contiguous groups of distinct values (ties never
            split), power-law group sizes, random ID order, categorical mask True. 1000 is the pools' |X| bound. The
            learnability filters read the group ORDINAL of these columns (the ID order is arbitrary, a depth-6 tree
            ensemble cannot use 257+ permuted IDs, and the model reads them as nominal through the mask).

Determinism: every draw comes from the namespace SeedSequence([*seed, CONFIG["seed_namespace"]]); with no factor
drawn the task arrays are exactly the graph v4 task of the same spec. Derived columns change the base spec (fewer
features), so that base is the graph v4 task of the reduced spec (also on fallback).

Classification: when copula, coarsen, relabel or highcard changed the table, the final table must pass the same
OOB/Brier unpredictability filter as the base (checked only if the base final table passes it, as in lookup.py);
relabel tables are also subject to the v4 trivial policy (OOB AUC >= .99 kept with probability .35). An invalid relabel
(constant score, or exact cuts that would split tied scores) or a rejected table redraws the factor parameters (same
factors, same width); after max_draws the base task is returned (flag fallback). Reasons are counted in v5_reasons
(task dict only, for pilots). Regression: the factors act on the task and calibration rows together, before the r2
signal filter and observation; highcard and relabel eligibility are judged on the task rows.

Missing values v2 (inject_structured): structured missingness patterns used at load time by train.py
(--missing-scheme v2), for both tasks.
"""
import math

import numpy as np

FACTORS = ("corr", "coarsen", "relabel", "highcard")
FLAGS = dict(copula=1, derived=2, coarsen=4, relabel=8, highcard=16, fallback=32)
REFILTER = FLAGS["copula"] | FLAGS["coarsen"] | FLAGS["relabel"] | FLAGS["highcard"]
# Persist the entire policy in meta.json; changing it requires a new version.
CONFIG = dict(
    version=1, seed_namespace=0x56355046,
    probabilities=dict(corr=0.30, coarsen=0.15, relabel=0.10, highcard=0.10),
    corr=dict(copula_probability=0.6, blocks=[1, 4], rho=[0.2, 0.7], derived=[1, 4], min_base_features=2,
              derived_kinds=["weighted_sum", "ratio", "product", "near_copy"], weighted_sum_sources=[2, 3],
              near_copy_noise=[0.01, 0.3], ratio_offset=[0.1, 1.0], clip=8.0,
              blocks_rule="at most k-1 blocks for k selected columns (one block has >= 2 columns)"),
    coarsen=dict(column_fraction=[0.3, 1.0], levels=[2, 8], modes=["grid", "quantile", "counts"],
                 mode_probabilities=[0.4, 0.4, 0.2], grid_step=[0.25, 2.0], count_mean=[0.3, 20.0],
                 count_spread=[0.3, 1.2], count_max=1000,
                 fallback="grid or counts constant on the task rows -> equal-frequency quantile bins"),
    relabel=dict(inputs=[1, 4], categorical_penalty=0.5, functions=["linear", "mlp", "trees", "product"],
                 function_probabilities=[0.35, 0.30, 0.25, 0.10], mlp_hidden=[2, 16],
                 mlp_activations=["tanh", "relu", "sin", "abs"], trees=[1, 8], tree_depth=[1, 3],
                 tree_quantiles=[0.1, 0.9], input_clip=5.0, exact_probability=0.5, temperature=[20.0, 200.0],
                 quota_tolerance=0.1, balanced_min_share=0.10, partition_max_runs=1024,
                 class_shares="cuts only between distinct scores (tied scores share a class in both modes); with at "
                              "most partition_max_runs distinct scores the partition of the runs closest to the base "
                              "counts, otherwise each cut at the run end nearest to its cumulative quota; exact base "
                              "counts when the score has no ties, otherwise total variation to the base shares <= "
                              "quota_tolerance, every class >= 2 rows, balanced tasks >= balanced_min_share; jitter "
                              "noise is drawn per distinct score; the score is evaluated once per distinct input row"),
    highcard=dict(min_rows=1028, columns=[1, 3], levels=[257, 1000], max_levels_per_row=0.25,
                  width_exponent=[0.5, 1.5], ties="never split", filter_view="group ordinal"),
    max_draws=8, trivial_oob_threshold=0.99, trivial_accept_probability=0.35,
    refilter="lightpfn.prior.generate._unpredictable (OOB/Brier, default PriorConfig) on the final table (highcard "
             "columns as group ordinals), applied when copula/coarsen/relabel/highcard changed it and the base final "
             "table passes it",
)
MISSING = dict(
    version=1, legacy_share=0.5, patterns=["rows", "target", "near_empty", "latent"],
    pattern_probabilities=[0.3, 0.3, 0.2, 0.2],
    rows=dict(rows=[0.05, 0.2], columns=[0.5, 0.9]),
    target=dict(columns=[1, 3], tail=[0.1, 0.3], rate=[0.5, 1.0], background=[0.0, 0.1],
                ties="random order inside the target sort"),
    near_empty=dict(columns=[0.5, 0.8], groups=[0.06, 0.16], observed=[0.01, 0.1], min_observed=4,
                    group_exponent=[0.9, 1.6]),
    latent=dict(proxies=[1, 3], columns=[0.2, 0.6], prevalence=[0.1, 0.5], noise=[0.25, 1.0],
                rate_off=[0.0, 0.1], rate_on=[0.3, 0.9], one_column="falls back to the rows pattern"),
    min_observed_train=2,
    stream="the legacy draws always consume the shared stream RNG exactly as v1; the v2 choice and the structured "
           "draws use a separate RNG, so v1 and v2 arms read the same groups",
)


def _loguniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def _loguniform_int(rng, lo, hi):
    return int(min(hi, max(lo, round(_loguniform(rng, lo, hi)))))


def factor_list(spec):
    factors = spec.get("v5_factors")
    if (not isinstance(factors, (list, tuple)) or not factors
            or any(not isinstance(f, str) or f not in FACTORS for f in factors)):
        raise ValueError("v5 factors must be a non-empty list of " + ",".join(FACTORS))
    if len(set(factors)) != len(factors):
        raise ValueError("repeated v5 factor")
    return tuple(sorted(factors))


def plan(spec):
    """(rng, plan): the factors drawn for this table and the derived-column count. Draws a fixed number of uniforms
    first, so the selection of one factor never depends on which other factors are enabled."""
    factors = factor_list(spec)
    seed = spec["seed"]
    seed = [int(seed)] if isinstance(seed, (int, np.integer)) else [int(s) for s in seed]
    rng = np.random.default_rng(np.random.SeedSequence([*seed, CONFIG["seed_namespace"]]))
    u = rng.random(len(FACTORS))
    chosen = [f for f, ui in zip(FACTORS, u) if f in factors and ui < CONFIG["probabilities"][f]]
    c = CONFIG["corr"]
    copula_u, derived_u = rng.random(), int(rng.integers(c["derived"][0], c["derived"][1] + 1))
    out = dict(requested=list(factors), factors=chosen, copula=False, derived=0)
    if "corr" in chosen:
        room = spec["n_features"] - c["min_base_features"]
        if copula_u < c["copula_probability"] or room < 1:
            out["copula"] = True
        else:
            out["derived"] = int(min(derived_u, room))
    return rng, out


def allowed_flags(p):
    """Bit mask of the flags a table with this plan may carry (pool identity checks)."""
    bits = FLAGS["copula"] if p["copula"] else 0
    bits |= FLAGS["derived"] if p["derived"] else 0
    for f in ("coarsen", "relabel", "highcard"):
        bits |= FLAGS[f] if f in p["factors"] else 0
    return bits


def _standardize(v, clip=None):
    v = np.asarray(v, np.float64)
    s = v.std()
    z = (v - v.mean()) / (s if s > 1e-12 else 1.0)
    return np.clip(z, -clip, clip) if clip else z


def _normal_scores(key):
    """Gaussian scores of the average ranks of key (ties share a score)."""
    from scipy.special import ndtri
    from scipy.stats import rankdata
    r = rankdata(key, method="average")
    return ndtri((r - 0.5) / len(key))


def _varies(v):
    return v.min() != v.max()


# ----------------------------------------------------------------------------------------------- feature factors
def derived_columns(rng, X, cat, k):
    """k new standardized numeric columns computed from existing numeric columns (appended)."""
    c = CONFIG["corr"]
    numeric = np.flatnonzero(~cat)
    kinds = []
    if k < 1 or not len(numeric):
        return X, cat, kinds
    new = []
    for _ in range(k):
        kind = str(rng.choice(c["derived_kinds"]))
        if len(numeric) < 2:
            kind = "near_copy"
        size = dict(weighted_sum=None, ratio=2, product=2, near_copy=1)[kind]
        if size is None:
            size = min(len(numeric), int(rng.integers(c["weighted_sum_sources"][0], c["weighted_sum_sources"][1] + 1)))
        src = rng.choice(numeric, size=size, replace=False)
        Z = np.stack([_standardize(X[:, j], c["clip"]) for j in src], 1)
        if kind == "weighted_sum":
            v = Z @ rng.normal(size=size)
        elif kind == "ratio":
            P = Z - Z.min(0) + np.array([_loguniform(rng, *c["ratio_offset"]) for _ in range(2)])
            v = P[:, 0] / P[:, 1]
        elif kind == "product":
            v = Z[:, 0] * Z[:, 1]
        else:
            v = rng.choice([-1.0, 1.0]) * Z[:, 0] + rng.uniform(*c["near_copy_noise"]) * rng.normal(size=len(Z))
        new.append(_standardize(v))
        kinds.append(kind)
    return np.concatenate([X, np.stack(new, 1)], 1), np.r_[cat, np.zeros(k, bool)], kinds


def highcard(rng, X, cat, n_task):
    """Recode 1-3 numeric columns as nominal IDs with exactly K levels on the first n_task rows. Returns
    {column: inverse ID permutation} (ID -> group ordinal, for the filters' view). Other rows (regression calibration)
    take the group of the largest task value not above them (the smallest group below every task value)."""
    h = CONFIG["highcard"]
    hi = min(h["levels"][1], int(h["max_levels_per_row"] * n_task))
    if n_task < h["min_rows"] or hi < h["levels"][0]:
        return {}
    wanted = int(rng.integers(h["columns"][0], h["columns"][1] + 1))
    chosen = []
    # Lazy eligibility scan in a random order: the same distribution as filtering every column first, fewer sorts.
    for j in rng.permutation(np.flatnonzero(~cat)):
        values = np.unique(X[:n_task, j])
        if len(values) >= h["levels"][0]:
            chosen.append((int(j), values))
            if len(chosen) == wanted:
                break
    done = {}
    for j, values in chosen:
        D = len(values)
        K = _loguniform_int(rng, h["levels"][0], min(hi, D))
        p = np.arange(1, K + 1, dtype=float) ** -rng.uniform(*h["width_exponent"])
        sizes = 1 + rng.multinomial(D - K, rng.permutation(p / p.sum()))
        group = np.repeat(np.arange(K), sizes)
        index = np.clip(np.searchsorted(values, X[:, j], side="right") - 1, 0, D - 1)
        ids = rng.permutation(K)
        X[:, j] = ids[group[index]].astype(np.float64)
        cat[j] = True
        inverse = np.empty(K, np.int64)
        inverse[ids] = np.arange(K)
        done[j] = inverse
    return done


def coarsen(rng, X, cat, n_task):
    """Coarsen a fraction of the numeric columns in place; returns (mode, coarsened column indices). A column must
    keep at least two values on the task rows."""
    c = CONFIG["coarsen"]
    numeric = np.flatnonzero(~cat)
    mode = str(rng.choice(c["modes"], p=c["mode_probabilities"]))
    if not len(numeric):
        return mode, []
    count = max(1, round(rng.uniform(*c["column_fraction"]) * len(numeric)))
    done = []
    for j in rng.choice(numeric, size=count, replace=False):
        x = X[:, j]
        K = _loguniform_int(rng, *c["levels"])  # drawn in every mode: fixed draw order
        v = None
        if mode == "grid":
            z = (x - np.median(x)) / max(x.std(), 1e-12)
            lo = -(K // 2)
            v = np.clip(np.round(z / _loguniform(rng, *c["grid_step"])), lo, lo + K - 1) + 0.0
        elif mode == "counts":
            s = rng.uniform(*c["count_spread"])
            rate = _loguniform(rng, *c["count_mean"]) * np.exp(s * _standardize(x, 8.0) - s * s / 2)
            v = np.minimum(np.floor(rate), c["count_max"])
        if v is None or not _varies(v[:n_task]):
            # Equal-frequency bins (ties stay in one bin), each value replaced by its bin mean. A cut is the last
            # value of its lower bin (side="left"), and the top value is never a cut, so a heavy mass at the minimum
            # or at the maximum, and a two-valued column, still leave two bins.
            cuts = np.unique(np.quantile(x, np.arange(1, K) / K, method="inverted_cdf"))
            cuts = cuts[cuts < x.max()]
            if not len(cuts) and _varies(x):
                cuts = np.array([x[x < x.max()].max()])
            b = np.searchsorted(cuts, x, side="left")
            v = (np.bincount(b, weights=x) / np.maximum(np.bincount(b), 1))[b]
        if _varies(v[:n_task]):
            X[:, j] = v
            done.append(int(j))
    return mode, done


def copula(rng, X, cat, n_task=None):
    """Blend 1-4 random column blocks toward shared Gaussian factors in rank space, keeping every column's multiset
    of values (numeric ties and counts, categorical level frequencies). Nominal levels get a random order first.
    With n_task < n (regression calibration rows) the values are reassigned inside the task rows and inside the other
    rows separately, so each part keeps its own multiset (highcard levels and coarsened values on the task rows)."""
    c = CONFIG["corr"]
    n, d = X.shape
    if d < 2:
        return []
    k = int(rng.integers(2, d + 1))
    columns = rng.permutation(d)[:k]
    n_blocks = int(rng.integers(c["blocks"][0], min(c["blocks"][1], k - 1) + 1))
    block = rng.integers(n_blocks, size=k)
    done = []
    for b in range(n_blocks):
        members = columns[block == b]
        if len(members) < 2:
            continue
        rho = rng.uniform(*c["rho"])
        latent = rng.normal(size=n)
        for j in members:
            x = X[:, j]
            if cat[j]:
                levels, inverse = np.unique(x, return_inverse=True)
                key = rng.permutation(len(levels))[inverse.ravel()].astype(np.float64)
            else:
                key = x
            out = np.empty(n)
            for part in ((slice(0, n)),) if n_task is None or n_task >= n else (slice(0, n_task), slice(n_task, n)):
                score = rho * latent[part] + math.sqrt(1 - rho * rho) * _normal_scores(key[part])
                block_out = np.empty(len(score))
                block_out[np.argsort(score, kind="stable")] = x[part][np.argsort(key[part], kind="stable")]
                out[part] = block_out
            X[:, j] = out
            done.append(int(j))
    return done


# ------------------------------------------------------------------------------------------------------- relabel
def relabel_score(rng, X, cat, eligible=None):
    """(score, meta): a standardized score from 1-4 eligible observed columns; score None when it is constant.
    Equal input rows get equal scores (deterministic function of the inputs)."""
    r = CONFIG["relabel"]
    n, d = X.shape
    columns = np.arange(d) if eligible is None else np.flatnonzero(eligible)
    if not len(columns):
        return None, dict(function=None, inputs=[])
    k = int(rng.integers(r["inputs"][0], min(r["inputs"][1], len(columns)) + 1))
    order = np.argsort(rng.random(len(columns)) + r["categorical_penalty"] * cat[columns], kind="stable")
    inputs = columns[order[:k]]
    Z = np.empty((n, k))
    for i, j in enumerate(inputs):
        if cat[j]:
            levels, inverse = np.unique(X[:, j], return_inverse=True)
            Z[:, i] = rng.normal(size=len(levels))[inverse.ravel()]  # per-level effects, no ordinal meaning
        else:
            Z[:, i] = _standardize(X[:, j], r["input_clip"])
    # Equal input rows must get bit-identical scores, and a BLAS product can differ in the last bit between two
    # equal rows: the function is evaluated once per distinct input row (Z is an elementwise map of the inputs).
    Zu, rows = np.unique(Z, axis=0, return_inverse=True)
    rows = rows.ravel()
    kind = str(rng.choice(r["functions"], p=r["function_probabilities"]))
    if kind == "linear":
        s = Zu @ rng.normal(size=k)
    elif kind == "mlp":
        H = int(rng.integers(r["mlp_hidden"][0], r["mlp_hidden"][1] + 1))
        act = str(rng.choice(r["mlp_activations"]))
        h = Zu @ rng.normal(scale=1 / math.sqrt(k), size=(k, H)) + rng.normal(size=H)
        h = dict(tanh=np.tanh, relu=lambda a: np.maximum(a, 0), sin=np.sin, abs=np.abs)[act](h)
        s = h @ rng.normal(scale=1 / math.sqrt(H), size=H)
        kind = f"mlp_{act}"
    elif kind == "trees":
        s = np.zeros(len(Zu))
        for _ in range(int(rng.integers(r["trees"][0], r["trees"][1] + 1))):
            D = int(rng.integers(r["tree_depth"][0], r["tree_depth"][1] + 1))
            leaf = np.zeros(len(Zu), np.int64)
            for _level in range(D):  # oblivious tree: one split per level, thresholds at quantiles of all rows
                j = int(rng.integers(k))
                t = np.quantile(Z[:, j], rng.uniform(*r["tree_quantiles"]))
                leaf = 2 * leaf + (Zu[:, j] > t)
            s += rng.normal(size=2 ** D)[leaf]
    else:
        s = (Zu @ rng.normal(size=k)) * (Zu @ rng.normal(size=k))
    s = s[rows]
    meta = dict(function=kind, inputs=[int(j) for j in inputs])
    if not np.isfinite(s).all() or s.std() < 1e-9:
        return None, meta
    return _standardize(s), meta


def _partition(ends, quotas, minimum):
    """Cuts (a subset of the run ends, the last end excluded) splitting ends[-1] rows into len(quotas) consecutive
    classes of >= minimum rows that minimize sum |class size - quota| (dynamic programming over run ends);
    None when no such split exists."""
    P = np.concatenate([[0], ends]).astype(np.int64)  # boundaries; P[-1] = n
    gap = P[None, :] - P[:, None]  # gap[a, b]: rows between boundary a and boundary b
    best = np.full(len(P), np.inf)
    best[0] = 0.0
    back = []
    for q in quotas:
        total = best[:, None] + np.where(gap >= minimum, np.abs(gap - q), np.inf)
        arg = np.argmin(total, axis=0)
        best = total[arg, np.arange(len(P))]
        back.append(arg)
    if not np.isfinite(best[-1]):
        return None
    cuts, i = [], len(P) - 1
    for arg in back[:0:-1]:  # classes C-1 .. 1: the boundary where each one starts
        i = int(arg[i])
        cuts.append(int(P[i]))
    return cuts[::-1]


def relabel_classes(rng, score, counts, balanced=False):
    """(labels, exact, reason): classes in random order along the score (exact) or along a jittered rank (noise per
    distinct score near the cuts). Cuts fall only between distinct scores, so tied scores (equal stored inputs) always
    share a class. With at most partition_max_runs distinct scores the cuts are the partition of the runs closest to
    the base counts (least total deviation); with more, each cut goes to the run end nearest to its cumulative quota.
    Exact base counts when the score has no ties; otherwise the realized shares must stay within quota_tolerance
    (total variation) of the base shares, every class keeps >= 2 rows and a balanced task >= balanced_min_share.
    labels None when invalid."""
    r = CONFIG["relabel"]
    n, C = len(score), len(counts)
    classes = rng.permutation(C)
    exact = bool(rng.random() < r["exact_probability"])
    values, inverse = np.unique(score, return_inverse=True)
    inverse = inverse.ravel()
    sizes = np.bincount(inverse, minlength=len(values))
    if exact:
        key = np.arange(len(values), dtype=float)
    else:
        a = _loguniform(rng, *r["temperature"])
        midrank = np.cumsum(sizes) - (sizes + 1) / 2
        key = midrank + rng.normal(size=len(values)) * (0.5 * n / (a * max(C - 1, 1)))
    if len(values) < C:
        return None, exact, "relabel_few_values"
    run = np.argsort(key, kind="stable")  # distinct scores in key order
    ends = np.cumsum(sizes[run])  # row count up to the end of each run
    quotas = counts[classes]
    minimum = max(2, math.ceil(r["balanced_min_share"] * n)) if balanced else 2
    if len(values) <= r["partition_max_runs"]:
        cuts = _partition(ends, quotas, minimum)  # discrete scores: the best partition over all run ends
        if cuts is None:
            return None, exact, "relabel_quota"
    else:  # (nearly) distinct scores: each cut at the run end nearest to its cumulative quota
        cuts, previous = [], 0
        for k, target in enumerate(np.cumsum(quotas)[:-1]):
            room = 2 * (C - 1 - k)  # rows still needed by the later classes
            candidates = ends[(ends >= previous + 2) & (ends <= n - room)]
            if not len(candidates):
                return None, exact, "relabel_quota"
            previous = int(candidates[np.argmin(np.abs(candidates - target))])
            cuts.append(previous)
    realized = np.diff([0, *cuts, n])
    if (0.5 * np.abs(realized - quotas).sum() / n > r["quota_tolerance"]
            or (balanced and realized.min() / n < r["balanced_min_share"])):
        return None, exact, "relabel_quota"
    position = np.empty(len(values), np.int64)
    position[run] = np.arange(len(values))
    run_class = np.searchsorted(np.array(cuts), ends, side="left")
    return classes[run_class[position[inverse]]], exact, None


# ------------------------------------------------------------------------------------------------ classification
def _features(rng, X, cat, p, n_task):
    """Apply highcard, coarsen and copula in place (derived columns are added by the caller).
    Returns flags, info, {highcard column: ID -> group ordinal}."""
    flags, info, ordinal = 0, {}, {}
    if "highcard" in p["factors"]:
        ordinal = highcard(rng, X, cat, n_task)
        info["highcard_columns"] = sorted(ordinal)
        flags |= FLAGS["highcard"] if ordinal else 0
    if "coarsen" in p["factors"]:
        info["coarsen_mode"], info["coarsen_columns"] = coarsen(rng, X, cat, n_task)
        flags |= FLAGS["coarsen"] if info["coarsen_columns"] else 0
    if p["copula"]:
        info["copula_columns"] = copula(rng, X, cat, n_task)
        flags |= FLAGS["copula"] if info["copula_columns"] else 0
    return flags, info, ordinal


def filter_view(X, ordinal):
    """Highcard columns as their group ordinals (float), other columns unchanged (copy only when needed)."""
    if not ordinal:
        return X
    V = np.array(X, dtype=np.float32 if X.dtype == np.float16 else X.dtype, copy=True)
    for j, inverse in ordinal.items():
        V[:, j] = inverse[np.asarray(X[:, j], np.float64).astype(np.int64)]
    return V


def generate_v5_task(spec):
    from lightpfn.prior import generate as g
    if spec.get("prior") != "graph" or spec.get("prior_version") != 4 or "lookup_probability" in spec:
        raise ValueError("v5 classification needs graph v4 without lookup")
    d = spec.get("n_features")
    if not isinstance(d, (int, np.integer)) or not 1 <= d <= g.MAX_LEVELS:
        raise ValueError("invalid number of features")
    rng, p = plan(spec)
    base = {k: v for k, v in spec.items() if k != "v5_factors"}
    if p["derived"]:
        base["n_features"] = spec["n_features"] - p["derived"]
    task = g.generate_task(base)
    return apply_classification(task, spec, rng, p)


def apply_classification(task, spec, rng, p):
    from lightpfn.prior.generate import MAX_ABS_X, _unpredictable
    out = dict(task, n_features=spec["n_features"], v5_flags=0, v5_draws=0, v5_oob_auc=float("nan"), v5_reasons={})
    if not p["factors"]:
        return out
    X0, cat0 = task["X"].astype(np.float64), task["cat_mask"].copy()
    y0 = task["y"].astype(np.int64)
    C = spec["n_classes"]
    counts = np.bincount(y0, minlength=C)
    reasons = {}
    base_passes = None
    for draw in range(1, CONFIG["max_draws"] + 1):
        X, cat, flags = X0.copy(), cat0.copy(), 0
        X, cat, kinds = derived_columns(rng, X, cat, p["derived"])
        flags |= FLAGS["derived"] if kinds else 0
        f, info, ordinal = _features(rng, X, cat, p, len(X))
        flags |= f
        # The exported representation first: relabel and the filter see exactly what the pool stores.
        X = np.clip(X, -MAX_ABS_X, MAX_ABS_X).astype(np.float16)
        keep = X.min(0) != X.max(0)
        if not np.isfinite(X).all() or not keep.any():
            reasons["invalid_table"] = reasons.get("invalid_table", 0) + 1
            continue
        position = np.cumsum(keep) - 1
        ordinal = {int(position[j]): inv for j, inv in ordinal.items() if keep[j]}
        X, cat = X[:, keep], cat[keep]
        # Factors left without a stored column are not applied.
        derived = range(X0.shape[1], X0.shape[1] + len(kinds))
        for flag, columns in (("highcard", ordinal), ("derived", derived), ("coarsen", info.get("coarsen_columns", [])),
                              ("copula", info.get("copula_columns", []))):
            if not any(keep[j] for j in columns) if flag != "highcard" else not columns:
                flags &= ~FLAGS[flag]
        y = y0
        if "relabel" in p["factors"]:
            score, _ = relabel_score(rng, X.astype(np.float64), cat)
            reason = "relabel_constant"
            if score is not None:
                new, _, reason = relabel_classes(rng, score, counts, bool(task.get("balanced_target", False)))
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            y, flags = new, flags | FLAGS["relabel"]
        metric = None
        if flags & REFILTER:
            metric = _unpredictable(filter_view(X, ordinal), y, None, return_metrics=True)
            if metric["reject"]:
                if base_passes is None:
                    base_passes = not _unpredictable(task["X"], y0, None, return_metrics=True)["reject"]
                if base_passes:
                    reasons["unpredictable"] = reasons.get("unpredictable", 0) + 1
                    continue
            if (flags & FLAGS["relabel"] and metric["oob_auc"] >= CONFIG["trivial_oob_threshold"]
                    and rng.random() >= CONFIG["trivial_accept_probability"]):
                reasons["trivial"] = reasons.get("trivial", 0) + 1
                continue
        out.update(X=X, y=y.astype(np.uint8), cat_mask=cat, v5_flags=flags, v5_draws=draw, v5_reasons=reasons)
        if metric is not None:
            out["v5_oob_auc"] = metric["oob_auc"]
        return out
    out.update(v5_flags=FLAGS["fallback"], v5_draws=CONFIG["max_draws"], v5_reasons=reasons)
    return out


# ---------------------------------------------------------------------------------------------------- regression
def apply_regression(rng, p, X, codes, location, n_task):
    """Factors on the task and calibration rows together (before the r2 signal filter and observation).
    X: (rows, d) float32 with graph v4 categorical values (exact level identities); codes: v4 ranks, -1 numeric.
    Returns X (float32), codes, location, meta, filter X (highcard columns as group ordinals). The relabel score
    replaces the SCM location (a function of the stored float32 features); relabel inputs and highcard levels are
    judged on the task rows."""
    meta = dict(version=CONFIG["version"], factors=p["requested"], drawn=list(p["factors"]),
                copula=bool(p["copula"]), derived=[], flags=0)
    if not p["factors"]:
        return X, codes, location, meta, X
    Xd = X.astype(np.float64)
    cat = codes[0] >= 0
    width = Xd.shape[1]
    Xd, cat, kinds = derived_columns(rng, Xd, cat, p["derived"])
    meta["derived"] = kinds
    meta["derived_columns"] = list(range(width, width + len(kinds)))
    flags = FLAGS["derived"] if kinds else 0
    f, info, ordinal = _features(rng, Xd, cat, p, n_task)
    flags |= f
    meta.update(info)
    X = Xd.astype(np.float32)
    if "relabel" in p["factors"]:
        eligible = X[:n_task].min(0) != X[:n_task].max(0)
        for attempt in range(1, CONFIG["max_draws"] + 1):
            score, rmeta = relabel_score(rng, X.astype(np.float64), cat, eligible)
            if score is not None and score[:n_task].std() < 1e-6:
                score = None  # varies only on the calibration rows: no signal on the observed task, redraw
            if score is not None:
                break
        meta["relabel"] = dict(rmeta, attempts=attempt, applied=score is not None)
        if score is not None:
            location, flags = score, flags | FLAGS["relabel"]
            meta["latent_semantics"] = "relabel score: exact function of the stored features"
    meta["flags"] = flags
    new_codes = np.full(X.shape, -1, np.int64)
    for j in np.flatnonzero(cat):
        new_codes[:, j] = np.unique(X[:, j], return_inverse=True)[1].ravel()
    return X, new_codes, np.asarray(location, np.float64), meta, filter_view(X, ordinal)


def remap_regression_meta(meta, keep):
    """Column indices in meta["v5"] after the task's constant-column drop; flags of factors left without columns
    are cleared."""
    position = np.cumsum(keep) - 1

    def remap(columns):
        return [int(position[j]) for j in columns if keep[j]]

    if "derived_columns" in meta:  # kinds and indices together
        meta["derived"] = [kind for kind, j in zip(meta.get("derived", []), meta["derived_columns"]) if keep[j]]
    for key, flag in (("highcard_columns", "highcard"), ("coarsen_columns", "coarsen"), ("copula_columns", "copula"),
                      ("derived_columns", "derived")):
        if key in meta:
            meta[key] = remap(meta[key])
            if not meta[key]:
                meta["flags"] &= ~FLAGS[flag]
    if "relabel" in meta:
        meta["relabel"]["inputs"] = remap(meta["relabel"]["inputs"])
    return meta


# -------------------------------------------------------------------------------------- missing values, train time
def inject_structured(rng, X, d, n_train, y):
    """In place: one structured missingness pattern on the first d columns of X (n, m), with at least
    min(2, available) observed train cells per real column. y: (n,) class IDs (integers) or regression targets.
    Returns the pattern name."""
    m = MISSING
    X_ok = isinstance(X, np.ndarray) and X.ndim == 2 and np.issubdtype(X.dtype, np.floating)
    n = len(X) if X_ok else 0
    y = np.asarray(y)
    if (not X_ok or not isinstance(d, (int, np.integer)) or not isinstance(n_train, (int, np.integer))
            or not 1 <= d <= X.shape[1] or not 1 <= n_train <= n or y.shape != (n,)
            or (np.issubdtype(y.dtype, np.floating) and not np.isfinite(y).all())):
        raise ValueError("invalid missingness dimensions/dtype/train budget/target")
    original = X[:, :d]
    if np.isinf(original).any() or np.any(np.isfinite(original[:n_train]).sum(0) == 0):
        raise ValueError("missingness requires an observed training value in every real column")
    pattern = str(rng.choice(m["patterns"], p=m["pattern_probabilities"]))
    if pattern == "latent" and d < 2:
        pattern = "rows"  # no proxy column distinct from the masked ones
    miss = np.zeros((n, d), bool)

    def some(total, lo, hi):
        return int(min(total, max(1, round(rng.uniform(lo, hi) * total))))

    if pattern == "rows":
        rows = rng.permutation(n)[:some(n, *m["rows"]["rows"])]
        cols = rng.permutation(d)[:some(d, *m["rows"]["columns"])]
        miss[np.ix_(rows, cols)] = True
    elif pattern == "target":
        t = m["target"]
        cols = rng.permutation(d)[:int(rng.integers(t["columns"][0], min(t["columns"][1], d) + 1))]
        if np.issubdtype(y.dtype, np.integer):
            selected = y == rng.choice(np.unique(y))
        else:
            k = some(n, *t["tail"])
            perm = rng.permutation(n)  # random order among tied targets: no train/query position bias
            order = perm[np.argsort(y[perm], kind="stable")]
            selected = np.zeros(n, bool)
            selected[order[-k:] if rng.random() < 0.5 else order[:k]] = True
        # Informative but not an oracle: missing with probability `rate` on the selected rows and `background` elsewhere.
        rate = np.where(selected, rng.uniform(*t["rate"]), rng.uniform(*t["background"]))
        miss[:, cols] = rng.random((n, len(cols))) < rate[:, None]
    elif pattern == "near_empty":
        e = m["near_empty"]
        cols = rng.permutation(d)[:some(d, *e["columns"])]
        groups = max(1, round(rng.uniform(*e["groups"]) * len(cols)))
        weights = np.arange(1, groups + 1, dtype=float) ** -rng.uniform(*e["group_exponent"])
        family = rng.choice(groups, size=len(cols), p=rng.permutation(weights / weights.sum()))
        family[:groups] = np.arange(groups)
        for gi in range(groups):
            members = cols[family == gi]
            keep = int(min(n, max(e["min_observed"], math.ceil(_loguniform(rng, *e["observed"]) * n))))
            observed = np.zeros(n, bool)
            observed[rng.permutation(n)[:keep]] = True
            miss[:, members] = ~observed[:, None]
    else:
        lat = m["latent"]
        k = int(rng.integers(lat["proxies"][0], min(lat["proxies"][1], d - 1) + 1))
        perm = rng.permutation(d)
        proxies, rest = perm[:k], perm[k:]
        cols = rest[:some(len(rest), *lat["columns"])]
        P = np.nan_to_num(original[:, proxies].astype(np.float64))
        P = (P - P.mean(0)) / np.maximum(P.std(0), 1e-6)
        score = _standardize(P @ rng.normal(size=k)) + _loguniform(rng, *lat["noise"]) * rng.normal(size=n)
        factor = score > np.quantile(score, 1 - rng.uniform(*lat["prevalence"]))
        blocks = int(rng.integers(1, max(1, len(cols) // 4) + 1))
        block = rng.integers(blocks, size=len(cols))
        off, on = rng.uniform(*lat["rate_off"], size=blocks), rng.uniform(*lat["rate_on"], size=blocks)
        rate = np.where(factor[:, None], on[block][None, :], off[block][None, :])
        miss[:, cols] = rng.random((n, len(cols))) < rate
    for j in np.flatnonzero(miss[:n_train].any(0)):
        observed = np.flatnonzero(np.isfinite(original[:n_train, j]))
        keep = min(m["min_observed_train"], len(observed))
        remaining = observed[~miss[observed, j]]
        if len(remaining) < keep:
            restore = rng.choice(observed[miss[observed, j]], keep - len(remaining), replace=False)
            miss[restore, j] = False
    X[:, :d][miss] = np.nan
    return pattern


# ------------------------------------------------------------------------------------------------- pool contracts
def check_flags(flags, draws):
    """Classification diagnostics of one task: no factor drawn (0, 0), an accepted draw (draws >= 1), or the fallback
    (only the fallback flag, after max_draws). Copula and derived columns exclude each other."""
    flags, draws = int(flags), int(draws)
    if not 0 <= flags < 2 * FLAGS["fallback"] or not 0 <= draws <= CONFIG["max_draws"]:
        raise ValueError("v5 diagnostics out of range")
    if flags & FLAGS["fallback"] and (flags != FLAGS["fallback"] or draws != CONFIG["max_draws"]):
        raise ValueError("inconsistent v5 fallback")
    if draws == 0 and flags:
        raise ValueError("v5 flags without a draw")
    if flags & FLAGS["copula"] and flags & FLAGS["derived"]:
        raise ValueError("copula and derived columns are exclusive")


def check_regression_meta(v):
    """meta["v5"] of a regression task."""
    if not isinstance(v, dict) or v.get("version") != CONFIG["version"]:
        raise ValueError("invalid v5 regression metadata")
    factors = list(factor_list(dict(v5_factors=v.get("factors"))))
    drawn, flags = v.get("drawn"), v.get("flags")
    for key in ("derived", "derived_columns", "highcard_columns", "coarsen_columns", "copula_columns"):
        if not isinstance(v.get(key, []), list):
            raise ValueError(f"invalid v5 regression {key}")
    if len(v.get("derived", [])) != len(v.get("derived_columns", v.get("derived", []))):
        raise ValueError("v5 regression derived kinds and columns disagree")
    if (v["factors"] != factors or not isinstance(drawn, list) or any(f not in factors for f in drawn)
            or drawn != [f for f in FACTORS if f in drawn] or type(flags) is not int
            or not 0 <= flags < FLAGS["fallback"] or type(v.get("copula")) is not bool):
        raise ValueError("invalid v5 regression factors/flags")
    allowed = allowed_flags(dict(factors=drawn, copula=v["copula"], derived=len(v.get("derived", []))))
    if flags & ~allowed or (v["copula"] and "corr" not in drawn) or (v["copula"] and v.get("derived")):
        raise ValueError("v5 regression flags disagree with the drawn factors")


def check_plan(spec, factors, flags, draws=None, drawn=None):
    """Pool identity: the diagnostics of a stored task agree with the deterministic plan of its coordinates."""
    _, p = plan(dict(spec, v5_factors=list(factors)))
    if drawn is not None and list(drawn) != list(p["factors"]):
        raise ValueError("v5 drawn factors disagree with the plan of these coordinates")
    if int(flags) & ~(allowed_flags(p) | FLAGS["fallback"]):
        raise ValueError("v5 flags disagree with the plan of these coordinates")
    if draws is not None and (int(draws) == 0) != (not p["factors"]):
        raise ValueError("v5 draws disagree with the plan of these coordinates")
