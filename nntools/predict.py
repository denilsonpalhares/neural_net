"""Load a finished run and predict P(up) for a block of the project."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from nntools import dataset, models


def predict_run(project: Path, run_dir: Path, block: str = "validation", drop_dead: bool = False):
    """Returns (sample rows DataFrame, p). Dead-zone hours are included by default:
    a trader cannot know in advance that the next move will be tiny."""
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    w = int(cfg["model"]["window"])
    feats, samples = dataset.load(project)
    f = run_dir / "features.json"          # runs made before this file existed used every feature
    cols = json.loads(f.read_text()) if f.exists() else list(feats.columns)
    X, rows = dataset.windows_meta(feats[cols], samples, block, w, drop_dead)
    model = models.build(cfg["model"], len(cols), w)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    xt, out = torch.from_numpy(X), []
    with torch.no_grad():
        for i in range(0, len(xt), 2048):
            out.append(torch.sigmoid(model(xt[i:i + 2048])).numpy())
    return rows, np.concatenate(out)
