"""Model registry: a project picks a model by name in its config (`model.type`)."""
from __future__ import annotations

REGISTRY: dict[str, callable] = {}


def register(name: str):
    def deco(fn):
        REGISTRY[name] = fn
        return fn
    return deco


def build(cfg: dict, n_features: int, window: int):
    """cfg is the project's `model` section. Returns an nn.Module that maps
    (batch, window, n_features) -> (batch,) logits of P(up)."""
    from nntools.models import cnn1d  # noqa: F401  (importing registers the models)
    kind = cfg["type"]
    if kind not in REGISTRY:
        raise KeyError(f"unknown model '{kind}'. available: {sorted(REGISTRY)}")
    return REGISTRY[kind](cfg, n_features, window)
