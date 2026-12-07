"""Training loop with early stopping on validation log-loss.

Everything a UI needs is written to the run folder while training:
    status.json     state (running|finished|stopped|error), epoch, best epoch, device
    metrics.jsonl   one line per epoch
    config.yaml     snapshot of the project config used
    best.pt         weights of the best epoch
    result.json     final metrics of the best epoch on validation
Create an empty file named STOP in the run folder to stop training cleanly.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch import nn

from nntools.eval.metrics import evaluate


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested but PyTorch sees no GPU")
    return torch.device(name)


def _predict(model: nn.Module, X: torch.Tensor, device, bs: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(X[i:i + bs].to(device))).cpu().numpy())
    return np.concatenate(out)


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def fit(model: nn.Module, Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray,
        tcfg: dict, device_name: str, run_dir: Path, log=print) -> dict:
    seed = int(tcfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device(device_name)
    model.to(device)

    epochs, patience = int(tcfg.get("epochs", 60)), int(tcfg.get("patience", 8))
    bs = int(tcfg.get("batch_size", 256))
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg.get("lr", 1e-3)),
                            weight_decay=float(tcfg.get("weight_decay", 0.01)))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 3))
    lossf = nn.BCEWithLogitsLoss()

    xtr, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype("float32"))
    xva = torch.from_numpy(Xva)
    n_params = sum(p.numel() for p in model.parameters())
    status = {"state": "running", "pid": os.getpid(), "device": str(device), "epoch": 0, "epochs": epochs, "best_epoch": None,
              "best_val_loss": None, "n_params": n_params, "n_train": len(Xtr), "n_val": len(Xva),
              "started_at": time.time()}
    _write(run_dir / "status.json", status)
    log(f"device={device} params={n_params} train={len(Xtr)} val={len(Xva)}")

    best, bad, t0 = float("inf"), 0, time.time()
    state = "finished"
    try:
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(len(xtr))
            run_loss = 0.0
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                xb, yb = xtr[idx].to(device), ytr_t[idx].to(device)
                opt.zero_grad()
                loss = lossf(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                run_loss += loss.item() * len(idx)
            p = _predict(model, xva, device)
            v_loss = float(log_loss(yva, np.clip(p, 1e-6, 1 - 1e-6)))
            rec = {"epoch": ep, "train_loss": run_loss / len(xtr), "val_loss": v_loss,
                   "val_acc": float(((p >= 0.5) == yva).mean()), "val_auc": float(roc_auc_score(yva, p)),
                   "lr": opt.param_groups[0]["lr"], "elapsed": time.time() - t0}
            with open(run_dir / "metrics.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            sched.step(v_loss)
            if v_loss < best - 1e-5:
                best, bad = v_loss, 0
                torch.save(model.state_dict(), run_dir / "best.pt")
                status["best_epoch"], status["best_val_loss"] = ep, v_loss
            else:
                bad += 1
            status.update(epoch=ep, updated_at=time.time())
            _write(run_dir / "status.json", status)
            log(f"epoch {ep:3d} train {rec['train_loss']:.4f} val {v_loss:.4f} acc {rec['val_acc']:.3f} "
                f"auc {rec['val_auc']:.3f} {'*' if bad == 0 else ''}")
            if (run_dir / "STOP").exists():
                state = "stopped"
                break
            if bad >= patience:
                log(f"early stop: no improvement for {patience} epochs")
                break
    except Exception as e:
        status.update(state="error", error=str(e))
        _write(run_dir / "status.json", status)
        raise

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    result = {"best_epoch": status["best_epoch"], "validation": evaluate(yva, _predict(model, xva, device))}
    _write(run_dir / "result.json", result)
    status.update(state=state, finished_at=time.time())
    _write(run_dir / "status.json", status)
    return result
