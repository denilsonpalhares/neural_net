"""Train the model configured in a project and store the run in runs/<timestamp>_<model>/."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import yaml

from nntools import dataset, models
from nntools.config import load_config
from nntools.train import loop


def run(project: Path, device: str | None = None, run_dir: Path | None = None,
        cfg: dict | None = None, log=print) -> dict:
    """`cfg` (optional) replaces the project config for this run only: a run can change
    model/train params, window (<= the built window) and a subset of the built feature groups
    without touching the project's config.yaml or rebuilding the dataset."""
    project = Path(project)
    cfg = cfg or load_config(project)
    stats = json.loads((dataset.processed_dir(project) / "stats.json").read_text())
    w = int(cfg["model"]["window"])
    if w > stats["window"]:
        raise ValueError(f"window {w} is larger than the built window {stats['window']}: rebuild the features")
    groups = cfg["features"]["groups"]
    unknown = set(groups) - set(stats["groups"])
    if unknown or not groups:
        raise ValueError(f"feature groups must be a non-empty subset of the built ones {stats['groups']}")
    cols = [c for c, f in stats["features"].items() if f["group"] in groups]

    feats, samples = dataset.load(project)
    feats = feats[cols]
    Xtr, ytr = dataset.windows(feats, samples, "train", w)
    Xva, yva = dataset.windows(feats, samples, "validation", w)

    if run_dir is None:
        run_dir = project / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['model']['type']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (run_dir / "features.json").write_text(json.dumps(cols))

    model = models.build(cfg["model"], Xtr.shape[2], w)
    log(f"run: {run_dir.name}  features={len(cols)} window={w}")
    return loop.fit(model, Xtr, ytr, Xva, yva, cfg.get("train", {}), device or cfg.get("device", "auto"), run_dir, log)
