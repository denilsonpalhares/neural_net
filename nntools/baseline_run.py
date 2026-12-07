"""Run baselines on a project (train -> validation). The TEST block is only touched with --test."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from nntools import dataset
from nntools.config import load_config
from nntools.eval.metrics import evaluate
from nntools.models.baseline import fit_best_c, flatten


def run(project: Path, with_test: bool = False) -> dict:
    project = Path(project)
    cfg = load_config(project)
    w = int(cfg["model"]["window"])
    feats, samples = dataset.load(project)
    Xtr, ytr = dataset.windows(feats, samples, "train", w)
    Xva, yva = dataset.windows(feats, samples, "validation", w)
    blocks = {"validation": (Xva, yva)}
    if with_test:
        blocks["test"] = dataset.windows(feats, samples, "test", w)

    res = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}
    # reference: always predict the train up-rate
    res["models"]["constant"] = {k: evaluate(y, np.full(len(y), ytr.mean())) for k, (_, y) in blocks.items()}
    for last in (1, 6, 24):
        m, c = fit_best_c(flatten(Xtr, last), ytr, flatten(Xva, last), yva)
        res["models"][f"logreg_last{last}"] = {
            "C": c, **{k: evaluate(y, m.predict_proba(flatten(X, last))[:, 1]) for k, (X, y) in blocks.items()}}
    out = project / "runs"
    out.mkdir(exist_ok=True)
    (out / f"baseline_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(res, indent=2))
    return res
