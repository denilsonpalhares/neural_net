from __future__ import annotations

from pathlib import Path

import yaml


def load_config(project: Path) -> dict:
    return yaml.safe_load((Path(project) / "config.yaml").read_text())


def merge(base: dict, override: dict) -> dict:
    """Deep-merge `override` into a copy of `base` (lists and scalars are replaced)."""
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def horizon_hours(cfg: dict) -> int:
    """Label horizon in hours (config `label.horizon`, e.g. '4h'). Must divide 24 so decisions align to the clock."""
    h = int(str(cfg["label"].get("horizon", "1h")).rstrip("h"))
    if h < 1 or 24 % h:
        raise ValueError(f"label.horizon must be 1, 2, 3, 4, 6, 8, 12 or 24 hours, got {h}")
    return h


def raw_project(project: Path, cfg: dict) -> Path:
    """Folder whose data/raw holds the candles: this project, or `data.raw_from` (relative to it)."""
    ref = (cfg.get("data") or {}).get("raw_from")
    return (Path(project) / ref).resolve() if ref else Path(project)
