"""LightPFN: compact tabular inference, pretrained only on synthetic data."""

__version__ = "2.0.1"
__all__ = ["Config", "LightPFN", "LightPFNClassifier", "LightPFNRegressor", "load_model", "load_pretrained", "save_model", "warmup", "__version__"]


def __getattr__(name):
    if name in ("Config", "LightPFN"):
        from lightpfn.model import lightpfn
        value = getattr(lightpfn, name)
    elif name == "LightPFNClassifier":
        try:
            from lightpfn.sklearn import LightPFNClassifier
        except ModuleNotFoundError as exc:
            if exc.name != "sklearn":
                raise
            raise ImportError("LightPFNClassifier requires scikit-learn: `pip install scikit-learn`.") from exc
        value = LightPFNClassifier
    elif name == "LightPFNRegressor":
        from lightpfn.regressor import LightPFNRegressor
        value = LightPFNRegressor
    elif name == "warmup":
        from lightpfn._warmup import warmup as value
    elif name in ("load_model", "load_pretrained", "save_model"):
        from lightpfn import checkpoint
        value = getattr(checkpoint, name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
