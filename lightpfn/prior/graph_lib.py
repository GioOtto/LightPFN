"""Fast CPU port of TabICL 2.2.0's structural causal model graph prior (`graph_lib`).

Derived from TabICL (https://github.com/soda-inria/tabicl, BSD-3-Clause License,
Copyright (c) 2025, Soda team @ Inria). Kept inside `lightpfn/prior/` (optional training code;
excluded from the published LightPFN inference wheel and sdist).

Two modes controlled by `fast` on `Context`:
- `fast=False`: bit-for-bit identical to `tabicl.prior.graph_lib` (verified by SHA256 digest tests
  against TabICL 2.2.0 across cls_v4, cls_v5, rule, reg_r2v3, reg_r2v4, s2cap), while removing pure
  Python overhead (`copy.copy(config)` x158k, recursive `GlobalSampler.numerical`, `Context` copies,
  per-call `assert`s, redundant `as_tensor`/`linspace`/`norm` wrappers).
- `fast=True` (opt-in `--fast-prior`): mathematically equivalent distribution with vectorized CPU
  kernels:
  1. `GlobalSampler.categorical(..., mode='meta')`: when `use_corrected_cat_meta_sampling=False` and
     `name not in globals`, TabICL builds a fresh `Context()` + `SimpleRandomWeights` with a uniform
     `randperm` and draws a single index then discards the weights; the exact marginal distribution is
     independent `Uniform(0..n_categories-1)` -> direct `np.random.randint(n_categories)` (saves ~23%
     of total task generation time).
  2. `fast_cdist_argmin` in `RandomDiscretizationFunction` and `CategoricalNeighborDiscretizer` (L2-sized
     SIMD `exp(p * log(|a-b|))`, no final `1/p` root, no full `(n, k)` allocation) and `fast_cdist_pow` in
     `RandomEMAssignmentFunction` (fused `q/p` exponent).
  3. `RandomTreeFunction`: bit-shifted flat index + `F.embedding_bag(..., mode='mean')` (zero `(N, T, O)`
     intermediate allocation).
  4. `SimpleRandomWeights`: vectorized `argsort(rand)` permutation when `n_batch > 1`.
  5. `RandomQuadraticFunction`: flat outer-product GEMM when `n_samples >= 512`.
  6. `RandomGPFunction`: in-place `add_().cos_()` avoiding two `(N, 256)` temporaries.
  7. Regression SCM policy (`reg_policy=True`): exact `lightpfn.prior.reg_scm.POLICY` operators with
     zero per-instance `MethodType` monkey-patching and single-pass `isfinite` check.
"""
import collections
import functools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from lightpfn.prior.fastmath import fast_cdist_argmin, fast_cdist_pow, fast_structural_bound

_LOG_LINSPACE_CACHE: Dict[int, torch.Tensor] = {}


def _log_linspace(n: int) -> torch.Tensor:
    t = _LOG_LINSPACE_CACHE.get(n)
    if t is None:
        t = torch.log(torch.linspace(1.0, n, n))
        if len(_LOG_LINSPACE_CACHE) < 1024:
            _LOG_LINSPACE_CACHE[n] = t
    return t


@dataclass
class PriorConfig:
    add_gaussian_noise: bool = False
    use_node_feature_importance: bool = True
    use_node_importance: bool = True
    use_node_l2_norm: bool = True
    allow_act_warping: bool = False
    allow_kumaraswamy_warping: bool = True
    disallow_y_warping: bool = False
    max_discretization_cardinality: int = 256
    filter_unpredictable_datasets: bool = False
    filter_unpredictable_graphs: bool = False
    min_n_nodes: int = 2
    max_n_nodes: int = 32
    cauchy_dag_offset: float = 0.0
    meta_sampling_mode: Literal["meta", "local", "global"] = "meta"
    random_matrix_types: Literal["default", "gaussian"] = "default"
    fct_types: str = "default"
    multi_fct_types: Literal["default", "concat", "agg"] = "default"
    cat_modes: str = "default"
    random_weights_types: Literal["simple", "uniform"] = "simple"
    subsample_feature_nodes: bool = True
    seq_lens_multiple_of: int = 1
    use_corrected_num_converters: bool = False
    use_corrected_cat_sizes: bool = False
    ensure_iid: bool = False
    remove_trivial_datasets: bool = False
    trivial_dataset_threshold: float = 0.05
    use_corrected_cat_meta_sampling: bool = False


# -------------------------------------------------------------------------------------- regression SCM policy helpers
_REG_MAX_GAIN = 100.0
_REG_INV_MIN_GAIN = 1.0 / _REG_MAX_GAIN
_REG_EXP_BOUND = 8.0
_REG_OUT_BOUND = 32.0
_REG_POW_MAX = 2.0
_REG_INT_POW = 2


def _bounded_exp(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(_REG_EXP_BOUND * torch.tanh(x / _REG_EXP_BOUND))


def _structural_bound(x: torch.Tensor, fast: bool = False) -> torch.Tensor:
    if fast:
        return fast_structural_bound(x, _REG_OUT_BOUND)
    s = float(x.sum())
    if not math.isfinite(s) and not bool(torch.isfinite(x).all()):
        raise FloatingPointError("nonfinite SCM operator, before observation; no silent repair")
    return _REG_OUT_BOUND * torch.tanh(x / _REG_OUT_BOUND)


# ------------------------------------------------------------------------------------------------------ base / sampler
class GlobalSampler:
    __slots__ = ("globals", "_meta_beta", "rng", "config", "fast", "reg_policy")

    def __init__(self, seed: Optional[int] = 0, config: Optional[PriorConfig] = None,
                 *, fast: bool = False, reg_policy: bool = False):
        self.globals: Dict[str, Any] = {}
        self._meta_beta: Dict[str, Tuple[float, float]] = {}
        self.rng = np.random.default_rng(seed=seed if seed is not None else np.random.randint(np.iinfo(np.int32).max))
        self.config = config or PriorConfig()
        self.fast = fast
        self.reg_policy = reg_policy

    def _draw_local(self, low: float, high: float, use_log: bool, use_int: bool,
                    boundary_mass: bool, size: Optional[Union[int, Tuple[int]]]):
        value = self.rng.random(size=size)
        return self._map_unit(value, low, high, use_log, use_int, boundary_mass, size)

    def _map_unit(self, value, low: float, high: float, use_log: bool, use_int: bool,
                  boundary_mass: bool, size):
        if size is None and self.fast:
            if use_log:
                low = math.log(low)
                high = math.log(high)
            if boundary_mass:
                value = 1.2 * value - 0.1
                if value < 0.0:
                    value = 0.0
                elif value > 1.0:
                    value = 1.0
            value = low + (high - low) * value
            if use_log:
                value = math.exp(value)
            if use_int:
                return int(np.rint(value))
            return value
        if use_log:
            low = np.log(low)
            high = np.log(high)
        if boundary_mass:
            if self.fast:
                value = np.minimum(np.maximum(1.2 * value - 0.1, 0.0), 1.0)
            else:
                value = np.clip(1.2 * value - 0.1, 0.0, 1.0)
        value = low + (high - low) * value
        if use_log:
            value = np.exp(value)
        if use_int:
            value = np.rint(value).astype(int)
        return value

    def numerical(
        self,
        name: str,
        low: float,
        high: float,
        use_log: bool = False,
        use_int: bool = False,
        mode: Literal["meta", "global", "local"] = "meta",
        boundary_mass: bool = False,
        size: Optional[Union[int, Tuple[int]]] = None,
    ):
        if self.reg_policy:
            if name in ("random_power_exponent", "relu_random_power_exponent", "neg_random_power_exponent"):
                high = _REG_POW_MAX
            elif name == "rand_int_power_exponent":
                low, high = _REG_INT_POW, _REG_INT_POW + 1
        if mode == "meta":
            m = self.config.meta_sampling_mode
            if m != "meta":
                mode = m
        if mode == "global":
            g = self.globals
            if name not in g:
                g[name] = self._draw_local(low, high, use_log, use_int, boundary_mass, size)
            return g[name]
        if mode == "meta":
            ab = self._meta_beta.get(name)
            if ab is None:
                loc_key = name + "__meta_beta-loc"
                sum_key = name + "__meta_beta-sum"
                g = self.globals
                loc = g.get(loc_key)
                if loc is None:
                    loc = self._draw_local(0.0, 1.0, False, False, False, None)
                    g[loc_key] = loc
                s = g.get(sum_key)
                if s is None:
                    s = self._draw_local(0.1, 10000.0, True, False, False, None)
                    g[sum_key] = s
                ab = (loc * s, (1.0 - loc) * s)
                self._meta_beta[name] = ab
            value = self.rng.beta(ab[0], ab[1], size=size)
            return self._map_unit(value, low, high, use_log, use_int, boundary_mass, size)
        return self._draw_local(low, high, use_log, use_int, boundary_mass, size)

    def randint(
        self,
        name: str,
        low: int,
        high: int,
        use_log: bool = False,
        mode: Literal["meta", "global", "local"] = "meta",
        boundary_mass: bool = False,
    ) -> int:
        val = self.numerical(name, low, high, use_log=use_log, mode=mode, boundary_mass=boundary_mass)
        if self.fast:
            iv = int(math.floor(val))
            return low if iv < low else (high - 1 if iv >= high else iv)
        return np.clip(np.floor(val).astype(int), low, high - 1)

    def categorical(self, name: str, n_categories: int, mode: Literal["meta", "global", "local"] = "meta") -> int:
        if mode == "meta":
            m = self.config.meta_sampling_mode
            if m != "meta":
                mode = m
        if mode == "global":
            if name not in self.globals:
                self.globals[name] = np.random.randint(n_categories)
            return self.globals[name]
        if mode == "meta":
            ext_name = name + "__meta_weights"
            use_corr = self.config.use_corrected_cat_meta_sampling
            query_name = ext_name if use_corr else name
            if self.fast and not use_corr and name not in self.globals:
                # Exact marginal distribution: fresh random weights uniformly permuted -> Uniform(0..n_categories-1).
                return int(np.random.randint(n_categories))
            if query_name not in self.globals:
                w = SimpleRandomWeights(Context(fast=self.fast)).sample(1, n_categories).squeeze(0)
                w /= w.sum()
                self.globals[ext_name] = w
            return np.random.choice(np.arange(n_categories), p=self.globals[ext_name].numpy())
        return np.random.randint(n_categories)

    def choice(self, name: str, categories: List[Any], mode: Literal["meta", "global", "local"] = "meta") -> Any:
        idx = self.categorical(name, len(categories), mode)
        item = categories[idx]
        if self.reg_policy and name == "acts_torch" and item is torch.exp:
            return _bounded_exp
        return item

    def boolean(self, name: str, mode: Literal["meta", "global", "local"] = "meta") -> bool:
        return self.categorical(name, 2, mode) == 1


class Context:
    __slots__ = ("device", "sampler", "config", "fast", "reg_policy", "operator_counts")

    def __init__(
        self,
        device: Union[torch.device, str] = "cpu",
        sampler: Optional[GlobalSampler] = None,
        config: Optional[PriorConfig] = None,
        seed: Optional[int] = None,
        *,
        fast: bool = False,
        reg_policy: bool = False,
        operator_counts: Optional[Dict[str, int]] = None,
    ):
        self.device = device
        self.config = config or PriorConfig()
        self.fast = fast
        self.reg_policy = reg_policy
        self.sampler = sampler or GlobalSampler(seed=seed, config=self.config, fast=fast, reg_policy=reg_policy)
        self.operator_counts = operator_counts


class PriorComponent:
    __slots__ = ("context", "sampler", "device", "config", "fast", "reg_policy")

    def __init__(self, context: Context):
        self.context = context
        self.sampler = context.sampler
        self.device = context.device
        self.config = context.config
        self.fast = context.fast
        self.reg_policy = context.reg_policy


class RandomTransformer(PriorComponent):
    __slots__ = ("fitted",)

    def __init__(self, context: Context):
        super().__init__(context)
        self.fitted = False

    def _fit(self, *args, **kwargs):
        pass

    def _transform(self, *args, **kwargs) -> Any:
        raise NotImplementedError()

    def __call__(self, *args, **kwargs) -> Any:
        if not self.fitted:
            self._fit(*args, **kwargs)
            self.fitted = True
        return self._transform(*args, **kwargs)


class RandomTensorSequential(RandomTransformer):
    __slots__ = ("tfms",)

    def __init__(self, context: Context, tfms: List[RandomTransformer]):
        super().__init__(context)
        self.tfms = tfms

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        for tfm in self.tfms:
            x = tfm(x)
        return x


class FeatureSpec:
    __slots__ = ("group", "cat_size")

    def __init__(self, *, group: str = "x", cat_size: int = 0):
        if "_" in group:
            raise ValueError("group must not contain an underscore")
        self.group = group
        self.cat_size = cat_size


class DatasetProperties:
    __slots__ = ("n_train", "n_test", "feature_specs")

    def __init__(self, n_train: int, n_test: int, cat_sizes: Dict[str, List[int]]):
        self.n_train = n_train
        self.n_test = n_test
        self.feature_specs = {
            f"{group}_{i}": FeatureSpec(group=group, cat_size=cat_size)
            for group in cat_sizes
            for i, cat_size in enumerate(cat_sizes[group])
        }


class Dataset:
    __slots__ = ("tensors", "feature_specs", "kwargs")

    def __init__(self, tensors: Dict[str, torch.Tensor], feature_specs: Dict[str, FeatureSpec], **kwargs):
        self.tensors = tensors
        self.feature_specs = feature_specs
        self.kwargs = kwargs

    def get_concat_tensors(self) -> Dict[str, torch.Tensor]:
        tensor_lists = collections.defaultdict(list)
        for feature_name, feature_spec in self.feature_specs.items():
            prefix = feature_spec.group
            feat_type = "cat" if feature_spec.cat_size > 1 else "num"
            tensor_lists[f"{prefix}_{feat_type}"].append(self.tensors[feature_name])
        return {name: torch.cat(tensors, dim=-1) for name, tensors in tensor_lists.items()}


# ------------------------------------------------------------------------------------------------------------- weights
class RandomWeights(PriorComponent):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        if self.config.random_weights_types == "simple":
            return SimpleRandomWeights(self.context).sample(n_batch, n)
        if self.config.random_weights_types == "uniform":
            return torch.rand(n_batch, n)
        raise ValueError(f"Unknown option {self.config.random_weights_types=}")


class SimpleRandomWeights(RandomWeights):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        decay_rate = torch.as_tensor(
            self.sampler.numerical(
                "simple_random_weights_decay_rate",
                0.1 / math.log(1 + n),
                6,
                use_log=True,
                boundary_mass=True,
                size=n_batch,
            ),
            dtype=torch.float32,
        )
        log_weights = -decay_rate[:, None] * _log_linspace(n)
        std_scale = torch.as_tensor(
            self.sampler.numerical("simple_random_weights_std_scale", 0.0001, 10, use_log=True, size=n_batch),
            dtype=torch.float32,
        )
        logits = log_weights + std_scale[:, None] * torch.randn(n_batch, n)
        if n_batch == 1:
            logits = logits[:, torch.randperm(n)]
        elif self.fast:
            perm = torch.argsort(torch.rand(n_batch, n), dim=1)
            logits = torch.gather(logits, 1, perm)
        else:
            logits = torch.stack([logits[i, torch.randperm(n)] for i in range(n_batch)], dim=0)
        weights = torch.softmax(logits, dim=-1)
        weights = math.sqrt(n) * (weights / torch.linalg.vector_norm(weights, dim=-1, keepdim=True))
        return weights


# --------------------------------------------------------------------------------------------------------- activations
def _sgn(x):
    return 2 * (x >= 0.0).float() - 1.0


def _heaviside(x):
    return (x >= 0.0).float()


def _unit_interval_indicator(x):
    return (torch.abs(x) <= 1.0).float()


def _rbf(x):
    return torch.exp(-(x ** 2))


def _identity(x):
    return x


def _log_clip_abs(x):
    return torch.log(torch.clamp(torch.abs(x), min=1e-6))


def _is_max(x):
    return (x == torch.max(x, dim=-1, keepdim=True).values).float()


def _rank(x):
    perm = torch.argsort(x, dim=-1)
    src = torch.arange(x.shape[-1], device=x.device)[None].expand(x.shape[0], -1)
    perms_inv = torch.empty_like(perm)
    perms_inv = torch.scatter(perms_inv, dim=1, index=perm, src=src)
    return perms_inv.float()


def _argsort_float(x):
    return torch.argsort(x, dim=-1).float()


def _modulo_act(x):
    return x - torch.floor(x)


ACTS = [
    torch.tanh, F.leaky_relu, F.elu, _identity, F.selu, F.silu, F.relu, F.softplus, F.relu6,
    F.hardtanh, _sgn, _heaviside, _rbf, torch.exp, _unit_interval_indicator, torch.sin,
    torch.square, torch.abs, _log_clip_abs, _rank, F.sigmoid, torch.round, _modulo_act,
    functools.partial(F.softmax, dim=-1), _is_max, _argsort_float, F.logsigmoid,
]


def _count_op(ctx: Context, name: str):
    if ctx.operator_counts is not None:
        ctx.operator_counts[name] = ctx.operator_counts.get(name, 0) + 1


class Standardize(RandomTransformer):
    __slots__ = ("mean_", "inv_std_")

    def __init__(self, context: Context):
        super().__init__(context)
        _count_op(context, "Standardize")

    def _fit(self, x: torch.Tensor):
        if self.reg_policy:
            v = x.double()
            self.mean_ = v.mean(0, keepdim=True).to(x.dtype)
            sd = v.std(0, keepdim=True, correction=0)
            self.inv_std_ = sd.clamp_min(_REG_INV_MIN_GAIN).reciprocal().to(x.dtype)
        elif self.fast:
            sd, mu = torch.std_mean(x, dim=0, correction=0, keepdim=True)
            self.mean_ = mu
            self.inv_std_ = 1.0 / (sd + 1e-4)
        else:
            self.mean_ = x.mean(dim=0, keepdim=True)
            self.inv_std_ = 1.0 / (x.std(dim=0, keepdim=True, correction=0) + 1e-4)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.reg_policy:
            return _structural_bound((x.double() - self.mean_.double()) * self.inv_std_.double()).to(x.dtype)
        return (x - self.mean_) * self.inv_std_


class L2Normalize(RandomTransformer):
    __slots__ = ("factor_",)

    def __init__(self, context: Context):
        super().__init__(context)
        _count_op(context, "L2Normalize")

    def _fit(self, x: torch.Tensor):
        if self.reg_policy:
            rms = x.double().square().sum(-1).mean().sqrt()
            self.factor_ = rms.clamp_min(_REG_INV_MIN_GAIN).reciprocal().to(x.dtype)
        else:
            self.factor_ = 1.0 / (x.square().sum(dim=-1).mean().sqrt() + 1e-8)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.reg_policy:
            return _structural_bound(x.double() * self.factor_.double()).to(x.dtype)
        return self.factor_ * x


class RandomRescale(RandomTransformer):
    __slots__ = ("scale_", "bias_")

    def _fit(self, x: torch.Tensor):
        self.scale_ = self.sampler.numerical("rr_scale", 1.0, 10.0, use_log=True)
        self.bias_ = -x[torch.randint(x.shape[0], size=(x.shape[1],)), torch.arange(x.shape[1])][None, :]

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale_ * (x + self.bias_)


class KumaraswamyWarping(RandomTransformer):
    __slots__ = ("min_", "max_", "a_", "b_")

    def _fit(self, x: torch.Tensor):
        self.min_ = x.min(dim=0).values
        self.max_ = x.max(dim=0).values
        self.a_ = self.sampler.numerical("kumaraswamy_a", 0.2, 5, use_log=True)
        self.b_ = self.sampler.numerical("kumaraswamy_b", 0.2, 5, use_log=True)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((x - self.min_) / (self.max_ - self.min_ + 1e-30), 0.0, 1.0)
        return 1.0 - (1.0 - x ** self.a_) ** self.b_


class RandomTorchActivation(RandomTransformer):
    __slots__ = ("act_",)

    def __init__(self, context: Context):
        super().__init__(context)
        _count_op(context, "RandomTorchActivation")

    def _fit(self, x: torch.Tensor):
        self.act_ = self.sampler.choice("acts_torch", ACTS)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.act_(x)


class RandomPowerReluActivation(RandomTransformer):
    __slots__ = ("exponent_",)

    def _fit(self, x: torch.Tensor):
        self.exponent_ = self.sampler.numerical("relu_random_power_exponent", 0.1, 10.0, use_log=True)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x) ** self.exponent_


class RandomPowerActivation(RandomTransformer):
    __slots__ = ("exponent_",)

    def _fit(self, x: torch.Tensor):
        self.exponent_ = self.sampler.numerical("random_power_exponent", 0.1, 10.0, use_log=True)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return _sgn(x) * (x.abs() ** self.exponent_)


class RandomNegPowerActivation(RandomTransformer):
    __slots__ = ("exponent_",)

    def _fit(self, x: torch.Tensor):
        self.exponent_ = -self.sampler.numerical("neg_random_power_exponent", 0.1, 10.0, use_log=True)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x.abs() + 1e-3) ** self.exponent_


class RandomIntPowerActivation(RandomTransformer):
    __slots__ = ("exponent_",)

    def _fit(self, x: torch.Tensor):
        self.exponent_ = self.sampler.randint("rand_int_power_exponent", 2, 6)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return x ** self.exponent_


_ACT_TYPES = [RandomTorchActivation] * 4 + [RandomPowerReluActivation, RandomPowerActivation]
_ACT_TYPES_PLAIN = [RandomTorchActivation] * 8 + [
    RandomPowerReluActivation, RandomPowerActivation, RandomNegPowerActivation, RandomIntPowerActivation,
]


class RandomActivation(RandomTransformer):
    __slots__ = ("act_",)

    def _fit(self, x: torch.Tensor):
        base_act = self.sampler.choice("act_type", _ACT_TYPES)(self.context)
        self.act_ = RandomTensorSequential(
            self.context,
            [Standardize(self.context), RandomRescale(self.context), base_act, Standardize(self.context)],
        )

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.act_(x)


class RandomActivationPlain(RandomTransformer):
    __slots__ = ("act_",)

    def _fit(self, x: torch.Tensor):
        self.act_ = self.sampler.choice("act_type_plain", _ACT_TYPES_PLAIN)(self.context)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.act_(x)


# -------------------------------------------------------------------------------------------------------------- points
class RandomGaussianPoints(PriorComponent):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        return torch.randn(n_batch, n)


class RandomUniformPoints(PriorComponent):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        return -1 + 2 * torch.rand(n_batch, n)


class RandomCirclePoints(PriorComponent):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        x = torch.randn(n_batch, n)
        x /= torch.linalg.vector_norm(x, ord=2, keepdim=True, dim=-1)
        u = torch.rand(n_batch, 1)
        return (u ** (1 / n)) * x


class RandomCovariancePoints(PriorComponent):
    __slots__ = ("_reg_covariance", "_reg_covariance_source")

    def __init__(self, context: Context):
        super().__init__(context)
        self._reg_covariance = None
        self._reg_covariance_source = None

    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        if self.reg_policy:
            if self._reg_covariance is None:
                self._reg_covariance = torch.randn(n, n) * RandomWeights(self.context).sample(1, n)
                src = self.sampler.choice("random_covariance_base_points", [RandomUniformPoints, RandomGaussianPoints])
                self._reg_covariance_source = src(self.context)
            return self._reg_covariance_source.sample(n_batch, n) @ self._reg_covariance.t()
        matrix = torch.randn(n, n) * RandomWeights(self.context).sample(1, n)
        base_points = self.sampler.choice("random_covariance_base_points", [RandomUniformPoints, RandomGaussianPoints])
        return base_points(self.context).sample(n_batch, n) @ matrix.t()


class RandomGaussianMixturePoints(PriorComponent):
    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        n_centers = self.sampler.randint("random_gmp_n_centers", 1, 16, use_log=True)
        weights = RandomWeights(self.context).sample(1, n_centers).squeeze(0)
        center_idxs = torch.multinomial(weights, num_samples=n_batch, replacement=True)
        centers = torch.randn(n_centers, n)
        matrices = torch.randn(n_centers, n, n) * RandomWeights(self.context).sample(n_centers, n)[:, None, :]
        matrices = matrices * torch.exp(torch.randn(1) + torch.randn(1) * torch.randn(n_centers, 1, 1))
        return centers[center_idxs] + (matrices[center_idxs] @ torch.randn(n_batch, n, 1)).squeeze(-1)


_BASE_POINT_TYPES = [RandomUniformPoints, RandomCirclePoints, RandomGaussianPoints, RandomCovariancePoints]


class RandomPoints(PriorComponent):
    __slots__ = ("_reg_root_transform", "_reg_root_source", "_reg_root_width")

    def __init__(self, context: Context):
        super().__init__(context)
        self._reg_root_transform = None
        self._reg_root_source = None
        self._reg_root_width = None

    def sample(self, n_batch: int, n: int) -> torch.Tensor:
        if self.reg_policy:
            if self._reg_root_transform is None:
                source = self.sampler.choice("random_base_points", _BASE_POINT_TYPES)
                self._reg_root_transform = RandomFunction(self.context, n, n)
                self._reg_root_source = source(self.context)
                self._reg_root_width = n
            if n != self._reg_root_width:
                raise ValueError("persistent root source width changed")
            return self._reg_root_transform(self._reg_root_source.sample(n_batch, n))
        base_points = self.sampler.choice("random_base_points", _BASE_POINT_TYPES)
        return RandomFunction(self.context, n, n)(base_points(self.context).sample(n_batch, n))


# ------------------------------------------------------------------------------------------------------------ matrices
def _row_normalize(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / (1e-6 + torch.linalg.vector_norm(matrix, dim=-1, keepdim=True))


class RandomGaussianMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        return torch.randn(n_batch, n, m)


class RandomWeightsMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        matrix = RandomWeights(self.context).sample(n_batch * n, m).reshape(n_batch, n, m)
        matrix *= torch.randn_like(matrix)
        return _row_normalize(matrix)


class RandomSingularValuesMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        k = min(n, m)
        U = torch.randn(n_batch, n, k)
        diag = RandomWeights(self.context).sample(n_batch, k)
        V = torch.randn(n_batch, k, m)
        return (U * diag[:, None, :]) @ V


class RandomKernelMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        d = 3
        points = RandomGaussianMixturePoints(self.context).sample(n_batch * (n + m), d).reshape(n_batch, n + m, d)
        dists = torch.cdist(points[:, :n], points[:, n:])
        dists *= self.sampler.numerical("random_kernel_matrix_dist_factor", 0.1, 10.0, use_log=True)
        return torch.exp(-dists) * torch.sign(torch.randn(n_batch, n, m))


_SIMPLE_MATRIX_TYPES = [
    RandomGaussianMatrix, RandomWeightsMatrix, RandomSingularValuesMatrix, RandomKernelMatrix,
]


class SimpleRandomMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        matrix_type = self.sampler.choice("simple_random_matrix_type", _SIMPLE_MATRIX_TYPES)
        mat = matrix_type(self.context).sample(n_batch, n, m)
        mat += 1e-6 * torch.randn(n_batch, n, m)
        return _row_normalize(mat)


class RandomActivationMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        matrix = RandomActivationPlain(self.context)(
            SimpleRandomMatrix(self.context).sample(n_batch, n, m).reshape(n_batch, n * m)
        ).reshape(n_batch, n, m)
        matrix += 1e-3 * torch.randn_like(matrix)
        return matrix


_ALL_MATRIX_TYPES = [
    RandomGaussianMatrix, RandomWeightsMatrix, RandomSingularValuesMatrix, RandomKernelMatrix, RandomActivationMatrix,
]


class RandomMatrix(PriorComponent):
    def sample(self, n_batch: int, n: int, m: int) -> torch.Tensor:
        if self.config.random_matrix_types == "default":
            matrix_types = _ALL_MATRIX_TYPES
        elif self.config.random_matrix_types == "gaussian":
            matrix_types = [RandomGaussianMatrix]
        else:
            raise ValueError(f"Unknown {self.config.random_matrix_types=}")
        matrix_type = self.sampler.choice("random_matrix_type", matrix_types)
        mat = matrix_type(self.context).sample(n_batch, n, m)
        mat += 1e-6 * torch.randn(n_batch, n, m)
        return _row_normalize(mat)


# ----------------------------------------------------------------------------------------------------------- functions
class RandomFunction(RandomTransformer):
    __slots__ = ("in_features", "out_features", "fct_")

    def __init__(self, context: Context, in_features: int, out_features: int):
        super().__init__(context)
        self.in_features = in_features
        self.out_features = out_features

    def _fit(self, x: torch.Tensor):
        if self.config.fct_types == "default":
            fct_types = _DEFAULT_FCT_TYPES
        else:
            fct_types = []
            for name in self.config.fct_types.split(","):
                if name in _PRESET_FCT_TYPES:
                    fct_types.extend(_PRESET_FCT_TYPES[name])
                else:
                    fct_types.append(_FCT_TYPES_DICT[name])
        fct_type = self.sampler.choice("random_function_fct_type", fct_types)
        self.fct_ = fct_type(self.context, self.in_features, self.out_features)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.fct_(x)


class CheapRandomFunction(RandomFunction):
    def _fit(self, x: torch.Tensor):
        fct_type = self.sampler.choice("cheap_random_function_fct_type", _CHEAP_FCT_TYPES)
        self.fct_ = fct_type(self.context, self.in_features, self.out_features)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        return self.fct_(x)


class RandomMLPFunction(RandomFunction):
    __slots__ = ("start_act_", "end_act_", "linears_", "acts_")

    def _fit(self, x: torch.Tensor):
        width = self.sampler.randint("nn_width", 1, 128, use_log=True)
        n_layers = self.sampler.randint("nn_n_layers", 1, 4, use_log=True)
        self.start_act_ = self.sampler.boolean("nn_start_act")
        self.end_act_ = self.sampler.boolean("nn_end_act")
        layer_sizes = [x.shape[-1]] + ([width] * (n_layers - 1)) + [self.out_features]
        self.linears_ = [
            RandomLinearFunction(self.context, n_in, n_out)
            for n_in, n_out in zip(layer_sizes[:-1], layer_sizes[1:])
        ]
        self.acts_ = [
            RandomActivation(self.context)
            for _ in range(n_layers - 1 + int(self.start_act_) + int(self.end_act_))
        ]

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        acts = self.acts_
        if self.start_act_:
            x = acts[0](x)
            acts = acts[1:]
        if self.end_act_:
            for lin, act in zip(self.linears_, acts):
                x = act(lin(x))
        else:
            for lin, act in zip(self.linears_[:-1], acts):
                x = act(lin(x))
            x = self.linears_[-1](x)
        return x


class RandomTreeFunction(RandomFunction):
    __slots__ = (
        "feature_imp_", "n_trees_", "depth_", "n_leaves_", "n_splits_", "n_leaf_values_",
        "split_dims_", "split_points_", "leaf_values_", "leaf_values_flat_", "tree_offsets_",
        "idx_multipliers_",
    )

    def _fit(self, x: torch.Tensor):
        self.feature_imp_ = torch.clamp(x.std(dim=0, correction=0), 1e-8)
        self.feature_imp_[~torch.isfinite(self.feature_imp_)] = 1e-8
        self.n_trees_ = int(self.sampler.numerical("rt_n_trees", 1, 128, use_log=True, use_int=True))
        self.depth_ = int(self.sampler.randint("rt_depth", 1, 8))
        self.n_leaves_ = 1 << self.depth_
        self.n_splits_ = self.n_trees_ * self.depth_
        self.n_leaf_values_ = self.n_trees_ * self.n_leaves_
        self.split_dims_ = torch.multinomial(self.feature_imp_, self.n_splits_, replacement=True)
        self.split_points_ = x[torch.randint(x.shape[0], size=(self.n_splits_,)), self.split_dims_]
        lv = torch.randn(self.n_leaf_values_, self.out_features)
        self.leaf_values_ = lv.reshape(self.n_trees_, self.n_leaves_, self.out_features)
        if self.fast:
            self.leaf_values_flat_ = lv
            self.tree_offsets_ = (torch.arange(self.n_trees_, dtype=torch.long) * self.n_leaves_)[None, :]
        else:
            self.idx_multipliers_ = (2 ** torch.arange(self.depth_, dtype=torch.long)).float()

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        split_sides = (x[:, self.split_dims_] > self.split_points_).reshape(x.shape[0], self.n_trees_, self.depth_)
        if self.fast:
            D = self.depth_
            lidx = split_sides[:, :, D - 1].to(torch.long)
            for k in range(D - 2, -1, -1):
                lidx.bitwise_left_shift_(1).bitwise_or_(split_sides[:, :, k].to(torch.long))
            return F.embedding_bag(lidx + self.tree_offsets_, self.leaf_values_flat_, mode="mean")
        leaf_idxs = torch.einsum("btd,d->bt", split_sides.float(), self.idx_multipliers_).long()
        tree_idxs = torch.arange(self.n_trees_, dtype=torch.long).expand(x.shape[0], self.n_trees_)
        return self.leaf_values_[tree_idxs, leaf_idxs].mean(dim=1)


class RandomDiscretizationFunction(RandomFunction):
    __slots__ = ("n_centers", "centers_", "p_", "targets_")

    def __init__(self, context: Context, in_features: int, out_features: int, n_centers: Optional[int] = None):
        super().__init__(context, in_features, out_features)
        self.n_centers = n_centers

    def _fit(self, x: torch.Tensor):
        if x.shape[0] < 2:
            assert x.shape[0] == 1
            self.n_centers = 1
            self.centers_ = x
        else:
            if self.n_centers is None:
                self.n_centers = int(self.sampler.randint(
                    "rand_discr_n_centers", 2, min(x.shape[0], self.config.max_discretization_cardinality), use_log=True
                ))
            else:
                self.n_centers = min(self.n_centers, x.shape[0])
            self.centers_ = x[torch.randperm(len(x))[: self.n_centers]]
        self.p_ = self.sampler.numerical("cat_disc_p", 0.5, 4.0, use_log=True)
        self.targets_ = RandomLinearFunction(self.context, self.in_features, self.out_features)(self.centers_)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.fast:
            closest_idx = fast_cdist_argmin(x, self.centers_, self.p_)
        else:
            closest_idx = torch.cdist(x, self.centers_, self.p_).argmin(dim=-1)
        return self.targets_[closest_idx]


class RandomGPFunction(RandomFunction):
    __slots__ = ("n_frequencies", "freqs_", "bias_", "weights_")

    def __init__(self, context: Context, in_features: int, out_features: int, n_frequencies: int = 256):
        super().__init__(context, in_features, out_features)
        self.n_frequencies = n_frequencies

    def _fit(self, x: torch.Tensor):
        a = self.sampler.numerical("gp_a", 2.0, 20.0, use_log=True)
        if self.sampler.boolean("generalized_gp_use_product_kernel"):
            u = torch.rand(self.in_features, self.n_frequencies).clamp_(1e-6, 1 - 1e-6)
            self.freqs_ = torch.pow(u, 1 / (1 - a)) - 1.0
        else:
            u = torch.rand(self.n_frequencies).clamp_(1e-6, 1 - 1e-6)
            invcdf = torch.pow(u, 1 / (1 - a)) - 1.0
            self.freqs_ = torch.randn(self.in_features, self.n_frequencies)
            self.freqs_ *= invcdf[None, :] / torch.linalg.vector_norm(self.freqs_, dim=0, keepdim=True)
            input_tfm = torch.randn(self.in_features, self.in_features)
            input_tfm = input_tfm * RandomWeights(self.context).sample(1, self.in_features).t()
            input_tfm *= self.sampler.numerical("rand_gen_gp_scale", 0.5, 10.0, use_log=True)
            self.freqs_ = input_tfm @ self.freqs_
        self.bias_ = (2 * math.pi) * torch.rand(1, self.n_frequencies)
        self.weights_ = torch.randn(self.n_frequencies, self.out_features) / math.sqrt(self.n_frequencies)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.fast:
            return (x @ self.freqs_).add_(self.bias_).cos_() @ self.weights_
        return torch.cos(x @ self.freqs_ + self.bias_) @ self.weights_


class RandomLinearFunction(RandomFunction):
    __slots__ = ("matrix_",)

    def __init__(self, context: Context, in_features: int, out_features: int):
        super().__init__(context, in_features, out_features)
        _count_op(context, "RandomLinearFunction")

    def _fit(self, x: torch.Tensor):
        self.matrix_ = RandomMatrix(self.context).sample(1, self.out_features, self.in_features).squeeze(0).t()

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.matrix_
        return _structural_bound(out, self.fast) if self.reg_policy else out


class RandomQuadraticFunction(RandomFunction):
    __slots__ = ("idxs_", "n_feat_", "tensor_3d_", "tflat_")

    def __init__(self, context: Context, in_features: int, out_features: int):
        super().__init__(context, in_features, out_features)
        _count_op(context, "RandomQuadraticFunction")

    def _fit(self, x: torch.Tensor):
        max_n_features = 20
        if x.shape[1] > max_n_features:
            self.idxs_ = torch.randperm(x.shape[1])[:max_n_features]
        else:
            self.idxs_ = torch.arange(x.shape[1])
        self.n_feat_ = len(self.idxs_) + 1
        self.tensor_3d_ = RandomMatrix(self.context).sample(self.out_features, self.n_feat_, self.n_feat_)
        self.tflat_ = (
            self.tensor_3d_.reshape(self.out_features, self.n_feat_ * self.n_feat_).t().contiguous()
            if self.fast else None
        )

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x[:, self.idxs_], torch.ones(x.shape[0], 1)], dim=-1)
        if self.fast and x.shape[0] >= 512:
            out = (x[:, :, None] * x[:, None, :]).reshape(x.shape[0], self.n_feat_ * self.n_feat_) @ self.tflat_
        else:
            out = torch.einsum("oij,bi,bj->bo", self.tensor_3d_, x, x)
        return _structural_bound(out, self.fast) if self.reg_policy else out


class RandomEMAssignmentFunction(RandomFunction):
    __slots__ = ("x_ind_", "stds_", "consts", "out_func_", "p_", "q_")

    def _fit(self, x: torch.Tensor):
        n_ind = int(self.sampler.randint("random_em_components", 2, max(16, 2 * self.out_features) + 1, use_log=True))
        self.x_ind_ = x[torch.randint(x.shape[0], size=(n_ind,))]
        self.x_ind_ += torch.randn_like(self.x_ind_)
        self.stds_ = torch.exp(self.sampler.numerical("gen_em_assignment_std_factor", 0.0, 1.0) * torch.randn(n_ind))
        self.consts = -torch.log(2 * torch.pi * self.stds_[None, :] ** 2) / 2
        self.out_func_ = RandomLinearFunction(self.context, in_features=n_ind, out_features=self.out_features)
        self.p_ = self.sampler.numerical("gen_em_assignment_p_inv", 1.0, 4.0, use_log=True)
        self.q_ = self.sampler.numerical("gen_em_assignment_q", 1.0, 2.0)

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        if self.fast:
            logits = self.consts - fast_cdist_pow(x, self.x_ind_, self.p_, self.q_, self.stds_)
        else:
            dists = torch.cdist(x, self.x_ind_, p=self.p_)
            logits = self.consts - torch.clamp(dists / self.stds_[None, :], min=0.0) ** self.q_
        return self.out_func_(torch.softmax(logits, dim=-1))


class RandomProductFunction(RandomFunction):
    __slots__ = ("fcts_",)

    def __init__(self, context: Context, in_features: int, out_features: int):
        super().__init__(context, in_features, out_features)
        _count_op(context, "RandomProductFunction")

    def _fit(self, x: torch.Tensor):
        self.fcts_ = [
            CheapRandomFunction(self.context, in_features=self.in_features, out_features=self.out_features)
            for _ in range(2)
        ]

    def _transform(self, x: torch.Tensor) -> torch.Tensor:
        out = self.fcts_[0](x) * self.fcts_[1](x)
        return _structural_bound(out, self.fast) if self.reg_policy else out


_FCT_TYPES_DICT = {
    "mlp": RandomMLPFunction, "tree": RandomTreeFunction, "disc": RandomDiscretizationFunction,
    "lin": RandomLinearFunction, "quad": RandomQuadraticFunction, "gp": RandomGPFunction,
    "em": RandomEMAssignmentFunction, "prod": RandomProductFunction,
}
_DEFAULT_FCT_TYPES = [
    RandomMLPFunction, RandomTreeFunction, RandomDiscretizationFunction, RandomLinearFunction,
    RandomQuadraticFunction, RandomGPFunction, RandomEMAssignmentFunction, RandomProductFunction,
]
_PRESET_FCT_TYPES = {
    "default": _DEFAULT_FCT_TYPES,
    "tabpfnv2": [RandomMLPFunction, RandomTreeFunction, RandomDiscretizationFunction],
}
_CHEAP_FCT_TYPES = [
    RandomGPFunction, RandomTreeFunction, RandomDiscretizationFunction, RandomLinearFunction, RandomQuadraticFunction,
]


# ----------------------------------------------------------------------------------------------------- multi-functions
class RandomConcatMultiFunction(RandomTransformer):
    __slots__ = ("out_features", "func_")

    def __init__(self, context: Context, out_features: int):
        super().__init__(context)
        self.out_features = out_features

    def _fit(self, x: List[torch.Tensor]):
        self.func_ = RandomFunction(self.context, sum(z.shape[-1] for z in x), self.out_features)

    def _transform(self, x: List[torch.Tensor]) -> torch.Tensor:
        return self.func_(torch.cat(x, dim=-1))


class RandomAggregationMultiFunction(RandomTransformer):
    __slots__ = ("out_features", "op_type_", "funcs_")

    def __init__(self, context: Context, out_features: int):
        super().__init__(context)
        self.out_features = out_features
        _count_op(context, "RandomAggregationMultiFunction")

    def _fit(self, x: List[torch.Tensor]):
        self.op_type_ = self.sampler.choice("aggregation_op_type", ["sum", "product", "max", "logsumexp"])
        self.funcs_ = [RandomFunction(self.context, tens.shape[-1], self.out_features) for tens in x]

    def _transform(self, x: List[torch.Tensor]) -> torch.Tensor:
        out_cat = torch.stack([f(tens) for f, tens in zip(self.funcs_, x)], dim=0)
        if self.op_type_ == "sum":
            out = torch.sum(out_cat, dim=0)
        elif self.op_type_ == "product":
            if self.reg_policy:
                return _structural_bound(out_cat.double().prod(0)).to(out_cat.dtype)
            out = torch.prod(out_cat, dim=0)
        elif self.op_type_ == "max":
            out = torch.max(out_cat, dim=0).values
        elif self.op_type_ == "logsumexp":
            out = torch.logsumexp(out_cat, dim=0)
        else:
            raise ValueError(f'Unknown op_type "{self.op_type_}"')
        return _structural_bound(out, self.fast) if self.reg_policy else out


_MULTI_FCT_TYPES = [RandomConcatMultiFunction, RandomAggregationMultiFunction]


class RandomMultiFunction(RandomTransformer):
    __slots__ = ("out_features", "func_")

    def __init__(self, context: Context, out_features: int):
        super().__init__(context)
        self.out_features = out_features

    def _fit(self, x: List[torch.Tensor]):
        m = self.config.multi_fct_types
        if m == "default":
            func_type = self.sampler.choice("multi_function_func_type", _MULTI_FCT_TYPES)
        elif m == "concat":
            func_type = RandomConcatMultiFunction
        elif m == "agg":
            func_type = RandomAggregationMultiFunction
        else:
            raise ValueError(f"Unknown option {m=}")
        self.func_ = func_type(self.context, self.out_features)

    def _transform(self, x: List[torch.Tensor]) -> torch.Tensor:
        return self.func_(x)


# ---------------------------------------------------------------------------------------------------------- converters
class NumericalConverter(RandomTransformer):
    __slots__ = ("disallow_warping", "mode_", "tfm_")

    def __init__(self, context: Context, disallow_warping: bool = False):
        super().__init__(context)
        self.disallow_warping = disallow_warping

    def get_n_features(self) -> int:
        return 1

    def _fit(self, x: torch.Tensor):
        modes = ["id"]
        if self.config.allow_kumaraswamy_warping and not self.disallow_warping:
            modes.append("kumar")
        if self.config.allow_act_warping and not self.disallow_warping:
            modes.append("act")
        self.mode_ = self.sampler.choice("num_conv_mode", modes)
        self.tfm_ = RandomActivation(self.context) if self.mode_ == "act" else KumaraswamyWarping(self.context)

    def _transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode_ == "id":
            return x, x
        if self.config.use_corrected_num_converters:
            return x, self.tfm_(x)
        return self.tfm_(x), x


class CategoricalNeighborDiscretizer(RandomTransformer):
    __slots__ = ("n_values", "centers_", "p_")

    def __init__(self, context: Context, n_values: int):
        super().__init__(context)
        self.n_values = n_values

    def _fit(self, x: torch.Tensor):
        self.centers_ = x[torch.randperm(len(x))[: self.n_values]]
        self.p_ = self.sampler.numerical("cat_disc_p", 0.5, 4.0, use_log=True)

    def _transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.fast:
            closest_idx = fast_cdist_argmin(x, self.centers_, self.p_)
        else:
            closest_idx = torch.cdist(x, self.centers_, p=self.p_).argmin(dim=-1)
        return self.centers_[closest_idx], closest_idx[:, None]


class CategoricalSoftmaxDiscretizer(RandomTransformer):
    __slots__ = ("n_values", "embeddings_", "standardize_", "bias_", "factor_")

    def __init__(self, context: Context, n_values: int):
        super().__init__(context)
        self.n_values = n_values

    def _fit(self, x: torch.Tensor):
        self.embeddings_ = RandomPoints(self.context).sample(self.n_values, self.n_values)
        self.standardize_ = Standardize(self.context)
        self.bias_ = torch.log(RandomWeights(self.context).sample(1, x.shape[1]) + 1e-4)
        self.factor_ = self.sampler.numerical("softmax_disc_factor", 0.1, 10, use_log=True)

    def _transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.factor_ * self.standardize_(x) + self.bias_
        x[~torch.isfinite(x)] = 0.0
        idxs = torch.multinomial(torch.softmax(x, dim=-1), num_samples=1, replacement=True).squeeze(-1)
        return self.embeddings_[idxs], idxs[:, None]


_ALL_CAT_MODES = [
    "neighbor_id", "neighbor_disc", "neighbor_func", "neighbor_int",
    "softmax_id", "softmax_disc", "softmax_int",
]
_NEIGHBOR_CAT_MODES = [cm for cm in _ALL_CAT_MODES if cm.startswith("neighbor")]
_SOFTMAX_CAT_MODES = [cm for cm in _ALL_CAT_MODES if cm.startswith("softmax")]


class CategoricalConverter(RandomTransformer):
    __slots__ = ("n_values", "mode", "disc", "n_features", "post_func")

    def __init__(self, context: Context, n_values: int):
        super().__init__(context)
        self.n_values = n_values
        cm = self.config.cat_modes
        if cm == "default":
            cat_modes = _ALL_CAT_MODES
        elif cm == "softmax":
            cat_modes = _SOFTMAX_CAT_MODES
        elif cm == "neighbor":
            cat_modes = _NEIGHBOR_CAT_MODES
        elif cm in _ALL_CAT_MODES:
            cat_modes = [cm]
        else:
            raise ValueError(f"Unknown value {cm=}")
        self.mode = self.sampler.choice("cat_mode", cat_modes)
        is_softmax = self.mode.startswith("softmax")
        self.disc = (
            CategoricalSoftmaxDiscretizer(self.context, n_values=n_values)
            if is_softmax else CategoricalNeighborDiscretizer(self.context, n_values=n_values)
        )
        if is_softmax:
            self.n_features = n_values
        else:
            self.n_features = (
                n_values if self.sampler.boolean("cat_use_all_features")
                else int(self.sampler.randint("cat_n_features", 1, n_values, use_log=True, mode="local"))
            )
        self.post_func = (
            CheapRandomFunction(self.context, self.n_features, self.n_features)
            if self.mode == "neighbor_func" else None
        )

    def get_n_features(self) -> int:
        return self.n_features

    def _transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_disc, x_idxs = self.disc(x)
        m = self.mode
        if m == "neighbor_id" or m == "softmax_id":
            return x, x_idxs
        if m == "neighbor_disc" or m == "softmax_disc":
            return x_disc, x_idxs
        if m == "neighbor_func":
            return self.post_func(x_disc), x_idxs
        if m == "neighbor_int" or m == "softmax_int":
            return x_idxs.float(), x_idxs
        raise ValueError(f'Unknown categorical mode "{m}"')


# ---------------------------------------------------------------------------------------------------- nodes & graph
class RandomNodeFunction(RandomTransformer):
    __slots__ = (
        "feature_specs", "converters_", "n_features_", "random_points_",
        "random_func_", "std_", "l2_norm_", "random_weights_",
    )

    def __init__(self, context: Context, feature_specs: Dict[str, FeatureSpec]):
        super().__init__(context)
        self.feature_specs = feature_specs
        _count_op(context, "RandomNodeFunction")

    def _fit(self, x: List[torch.Tensor], n_samples: int):
        self.converters_ = {}
        for feature_name, feature_spec in self.feature_specs.items():
            cat_size = feature_spec.cat_size
            self.converters_[feature_name] = (
                CategoricalConverter(self.context, n_values=cat_size)
                if cat_size > 0
                else NumericalConverter(
                    self.context, disallow_warping=self.config.disallow_y_warping and feature_spec.group == "y"
                )
            )
        self.n_features_ = int(self.sampler.randint("node_n_latent_features", 1, 32, use_log=True))
        if self.converters_:
            self.n_features_ += sum(c.get_n_features() for c in self.converters_.values())
        self.random_points_ = RandomPoints(self.context)
        self.random_func_ = RandomMultiFunction(self.context, out_features=self.n_features_)
        self.std_ = Standardize(self.context)
        self.l2_norm_ = L2Normalize(self.context)
        self.random_weights_ = RandomWeights(self.context)

    def _transform(self, x: List[torch.Tensor], n_samples: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.random_points_.sample(n_samples, self.n_features_) if not x else self.random_func_(x)
        if self.config.use_node_feature_importance:
            x = self.std_(x)
            weights = self.random_weights_.sample(1, x.shape[1]).squeeze(0)
            weights = weights / weights.square().mean().sqrt()
            x = x * weights[None, :]
        if self.config.use_node_l2_norm:
            x = self.l2_norm_(x)
        out_features = {}
        start_idx = 0
        for name, converter in self.converters_.items():
            end_idx = start_idx + converter.get_n_features()
            tens, feat = converter(x[:, start_idx:end_idx])
            x[:, start_idx:end_idx] = tens
            out_features[name] = feat
            start_idx = end_idx
        if self.config.add_gaussian_noise:
            noise_level = self.sampler.numerical("gaussian_noise_sigma", low=1e-5, high=1e0, use_log=True)
            x = x + noise_level * torch.randn_like(x)
        if self.config.use_node_importance:
            x = x * self.sampler.numerical("node_importance", low=0.1, high=10.0, use_log=True)
        if self.reg_policy:
            out_features = {
                k: _structural_bound(v, self.fast) if self.feature_specs[k].cat_size == 0 else v
                for k, v in out_features.items()
            }
            return _structural_bound(x, self.fast), out_features
        return x, out_features


class RandomGraphFunction(RandomTransformer):
    __slots__ = ("dag", "node_feature_specs", "nodes_", "should_compute_")

    def __init__(self, context: Context, dag: List[List[int]], node_feature_specs: List[Dict[str, FeatureSpec]]):
        super().__init__(context)
        self.dag = dag
        self.node_feature_specs = node_feature_specs

    def _fit(self, n_samples: int):
        self.nodes_ = [RandomNodeFunction(self.context, feature_specs=fs) for fs in self.node_feature_specs]
        should = [False] * len(self.nodes_)
        for node_idx in range(len(self.nodes_) - 1, -1, -1):
            if self.node_feature_specs[node_idx]:
                should[node_idx] = True
            if should[node_idx]:
                for parent in self.dag[node_idx]:
                    should[parent] = True
        self.should_compute_ = should

    def _transform(self, n_samples: int) -> Dict[str, torch.Tensor]:
        n_nodes = len(self.node_feature_specs)
        node_values = [None] * n_nodes
        features = {}
        for node_idx in range(n_nodes):
            if self.should_compute_[node_idx]:
                node_values[node_idx], out_features = self.nodes_[node_idx](
                    [node_values[parent] for parent in self.dag[node_idx]], n_samples
                )
                features.update(out_features)
        return features


class RandomDAG(PriorComponent):
    def sample(self, n_nodes: int) -> List[List[int]]:
        offset = np.random.standard_cauchy() + self.config.cauchy_dag_offset
        output_importances = torch.tensor(np.random.standard_cauchy(n_nodes))
        input_importances = torch.tensor(np.random.standard_cauchy(n_nodes))
        logits = offset + output_importances[None, :] + input_importances[:, None]
        adj = torch.rand_like(logits) <= torch.sigmoid(logits)
        return [[i_in for i_in in range(i_out) if adj[i_in, i_out]] for i_out in range(n_nodes)]


def check_x_y_ancestors_overlap(graph: List[List[int]], node_feature_specs: List[Dict[str, FeatureSpec]]) -> bool:
    n = len(graph)
    ax = np.zeros(n, dtype=np.bool_)
    ay = np.zeros(n, dtype=np.bool_)
    for node_idx in range(n - 1, -1, -1):
        for fs in node_feature_specs[node_idx].values():
            if fs.group == "x":
                ax[node_idx] = True
            elif fs.group == "y":
                ay[node_idx] = True
        if ax[node_idx]:
            for p in graph[node_idx]:
                ax[p] = True
        if ay[node_idx]:
            for p in graph[node_idx]:
                ay[p] = True
    return bool(np.any(ax & ay))


def sample_categorical_sizes(n_features: int, context: Context, max_cat_size: int = 100) -> List[int]:
    cat_fraction = np.clip(np.random.uniform(-0.5, 1.2), 0.0, 1.0)
    n_cat = round(n_features * cat_fraction)
    n_cont = n_features - n_cat
    n_local = int(context.sampler.randint("cat_sizes_n_local", 0, n_cat + 1, mode="local", boundary_mass=True))
    n_meta = n_cat - n_local
    if context.config.use_corrected_cat_sizes:
        cat_size_limit = int(context.sampler.randint("cat_size_limit", 2, max_cat_size + 1, mode="local", use_log=True))
    else:
        cat_size_limit = int(context.sampler.randint("cat_size_limit", 2, min(10, max_cat_size + 1), use_log=True))
    return (
        [0] * n_cont
        + [int(context.sampler.randint("cat_size", 2, cat_size_limit + 1, use_log=True, mode="local"))
           for _ in range(n_local)]
        + [int(context.sampler.randint("cat_size", 2, min(10, cat_size_limit + 1), use_log=True, mode="meta"))
           for _ in range(n_meta)]
    )
