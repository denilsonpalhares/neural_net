"""Web server for neural_net.  Run from neural_net/:

    .venv/bin/python -m uvicorn server.app:app --port 8100
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from nntools import dataset
from nntools import evolve, oos, predict, walkforward
from nntools.config import horizon_hours, merge, raw_project
from nntools.eval import backtest as bt
from nntools.data import binance

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ROOT / "projects"
STATIC = Path(__file__).resolve().parent / "static"
TF_RULE = {"1h": None, "4h": "4h", "1d": "1D", "1w": "W-MON"}
MAX_POINTS = 2000

app = FastAPI(title="neural_net")


def project_dir(name: str) -> Path:
    # only names that exist as real project folders: blocks path traversal
    if name not in {p.name for p in PROJECTS.iterdir() if (p / "config.yaml").exists()}:
        raise HTTPException(404, f"unknown project: {name}")
    return PROJECTS / name


def config_of(p: Path) -> dict:
    return yaml.safe_load((p / "config.yaml").read_text())


@lru_cache(maxsize=8)
def _load(path: str, symbol: str, interval: str, stamp: tuple) -> pd.DataFrame:
    return binance.load(Path(path), symbol, interval)


def candles_of(p: Path) -> pd.DataFrame:
    cfg = config_of(p)
    rp = raw_project(p, cfg)            # a project may reuse the candles of another one
    d = binance.raw_dir(rp, cfg["symbol"], cfg["interval"])
    stamp = tuple(sorted((f.name, f.stat().st_mtime_ns) for f in d.glob("*.parquet")))
    return _load(str(rp), cfg["symbol"], cfg["interval"], stamp)


def iso(t) -> str:
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


@app.get("/api/projects")
def list_projects():
    out = []
    for p in sorted(PROJECTS.iterdir()):
        if (p / "config.yaml").exists():
            cfg = config_of(p)
            out.append({"name": p.name, "symbol": cfg.get("symbol"), "interval": cfg.get("interval")})
    return out


@app.get("/api/projects/{name}/data/summary")
def data_summary(name: str):
    p = project_dir(name)
    cfg = config_of(p)
    df = candles_of(p)
    if df.empty:
        return {"config": cfg, "rows": 0, "years": [], "gaps": [], "stats": {}}
    q = binance.check_quality(df, cfg["interval"])
    years = df.groupby(df["open_time"].dt.year).agg(
        rows=("close", "size"), first=("open_time", "min"), last=("open_time", "max"),
        low=("low", "min"), high=("high", "max"), volume=("volume", "sum"))
    manifest_file = p / "data" / "manifest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    return {
        "config": cfg,
        "updated_at": manifest.get("updated_at"),
        "rows": int(len(df)),
        "first": iso(df["open_time"].min()),
        "last": iso(df["open_time"].max()),
        "duplicates": q["duplicates"],
        "gaps": q["gaps"],
        "nan_cells": int(df[["open", "high", "low", "close", "volume"]].isna().sum().sum()),
        "years": [{"year": int(y), "rows": int(r.rows), "first": iso(r["first"]), "last": iso(r["last"]),
                   "low": r.low, "high": r.high, "volume": r.volume} for y, r in years.iterrows()],
        "split": cfg.get("split", {}),
    }


def _slice(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    t = df["open_time"]
    if start:
        df = df[t >= pd.Timestamp(start, tz="UTC")]
        t = df["open_time"]
    if end:
        df = df[t < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
    return df


@app.get("/api/projects/{name}/data/candles")
def data_candles(name: str, tf: str = Query("1d"), start: str | None = None, end: str | None = None):
    """OHLCV for the chart, resampled to `tf`. Returns at most MAX_POINTS (the latest ones)."""
    if tf not in TF_RULE:
        raise HTTPException(400, "tf must be one of " + ", ".join(TF_RULE))
    df = _slice(candles_of(project_dir(name)), start, end)
    if TF_RULE[tf]:
        df = (df.set_index("open_time")
                .resample(TF_RULE[tf], label="left", closed="left")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                .dropna().reset_index())
    total = len(df)
    df = df.tail(MAX_POINTS)
    return {
        "tf": tf, "total": total, "truncated": total > MAX_POINTS,
        "t": [iso(x) for x in df["open_time"]],
        "o": df["open"].tolist(), "h": df["high"].tolist(), "l": df["low"].tolist(),
        "c": df["close"].tolist(), "v": df["volume"].round(4).tolist(),
    }


@app.get("/api/projects/{name}/data/rows")
def data_rows(name: str, start: str | None = None, end: str | None = None,
              page: int = Query(0, ge=0), size: int = Query(50, ge=1, le=500)):
    """Raw 1h rows, newest first, paginated."""
    df = _slice(candles_of(project_dir(name)), start, end).iloc[::-1]
    total = len(df)
    part = df.iloc[page * size:(page + 1) * size]
    rows = [{"t": iso(r.open_time), "o": r.open, "h": r.high, "l": r.low, "c": r.close,
             "v": round(r.volume, 4), "trades": int(r.trades),
             "taker_buy_ratio": round(r.taker_buy_base / r.volume, 4) if r.volume else None}
            for r in part.itertuples()]
    return {"total": total, "page": page, "size": size, "rows": rows}


def _built(p: Path) -> bool:
    return (dataset.processed_dir(p) / "stats.json").exists()


@app.get("/api/projects/{name}/features/summary")
def features_summary(name: str):
    p = project_dir(name)
    if not _built(p):
        return {"built": False}
    stats = json.loads((dataset.processed_dir(p) / "stats.json").read_text())
    stats["built"] = True
    stats["split"] = config_of(p).get("split", {})
    return stats


@app.post("/api/projects/{name}/features/build")
def features_build(name: str):
    p = project_dir(name)
    try:
        dataset.build(p)
    except Exception as e:  # surface config/data problems in the UI
        raise HTTPException(400, str(e))
    return features_summary(name)


@app.get("/api/projects/{name}/features/series")
def features_series(name: str, feature: str, tf: str = "1d"):
    """One normalised feature over time (mean per period), plus the label rate per period."""
    p = project_dir(name)
    if not _built(p):
        raise HTTPException(409, "features not built")
    if tf not in TF_RULE or tf == "1h":
        tf = "1d"
    feats, samples = dataset.load(p)
    if feature not in feats.columns:
        raise HTTPException(404, f"unknown feature: {feature}")
    rule = TF_RULE[tf]
    v = feats[feature].where(samples["usable"]).resample(rule, label="left", closed="left").mean()
    up = samples["y"].where(samples["usable"] & ~samples["dead"]).resample(rule, label="left", closed="left").mean()
    keep = v.notna()
    return {"tf": tf, "t": [iso(x) for x in v.index[keep]],
            "v": [round(float(x), 4) for x in v[keep]],
            "up": [None if pd.isna(x) else round(float(x), 3) for x in up[keep]]}


# ------------------------------------------------------------------ training runs
RUN_ID = re.compile(r"^[\w.-]+$")


def run_dir_of(p: Path, run_id: str) -> Path:
    d = p / "runs" / run_id
    if not RUN_ID.match(run_id) or not (d / "status.json").exists():
        raise HTTPException(404, f"unknown run: {run_id}")
    return d


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def read_status(d: Path) -> dict:
    st = json.loads((d / "status.json").read_text())
    # a run whose process vanished without finishing crashed (or was killed)
    if st.get("state") in ("running", "starting") and not _alive(st.get("pid")):
        st["state"] = "crashed"
    return st


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _metrics(d: Path) -> list[dict]:
    f = d / "metrics.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


def run_summary(d: Path) -> dict:
    st, cfg, m = read_status(d), _json_yaml(d / "config.yaml"), _metrics(d)
    res = _json(d / "result.json")
    best = res["validation"] if res else None
    t = {x["threshold"]: x for x in best["by_threshold"]} if best else {}
    return {
        "id": d.name, "state": st.get("state"), "device": st.get("device"), "epoch": st.get("epoch"),
        "epochs": st.get("epochs"), "best_epoch": st.get("best_epoch"), "n_params": st.get("n_params"),
        "started_at": st.get("started_at"), "elapsed": m[-1]["elapsed"] if m else None,
        "model": cfg.get("model", {}) if cfg else {}, "train": cfg.get("train", {}) if cfg else {},
        "groups": cfg.get("features", {}).get("groups") if cfg else None,
        "val_loss": best["log_loss"] if best else st.get("best_val_loss"),
        "val_auc": best["auc"] if best else None,
        "val_acc": t[0.5]["accuracy"] if t else None,
        "acc_55": t[0.55]["accuracy"] if t else None, "n_55": t[0.55]["n"] if t else None,
    }


def _json_yaml(path: Path):
    return yaml.safe_load(path.read_text()) if path.exists() else None


@app.get("/api/system")
def system_info():
    import torch
    return {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "cpus": os.cpu_count()}


@app.get("/api/projects/{name}/config")
def get_config(name: str):
    p = project_dir(name)
    out = {"config": config_of(p)}
    if _built(p):
        out["built"] = json.loads((dataset.processed_dir(p) / "stats.json").read_text())
        out["built"].pop("features", None)
    return out


@app.get("/api/projects/{name}/runs")
def list_runs(name: str):
    p = project_dir(name)
    runs = sorted((d for d in (p / "runs").glob("*") if (d / "status.json").exists()), key=lambda d: d.name, reverse=True)
    base = sorted((p / "runs").glob("baseline_*.json"))
    baseline = None
    if base:
        m = json.loads(base[-1].read_text())["models"]
        baseline = {k: {"val_loss": v["validation"]["log_loss"], "val_auc": v["validation"]["auc"],
                        "val_acc": next(t["accuracy"] for t in v["validation"]["by_threshold"] if t["threshold"] == 0.5)}
                    for k, v in m.items()}
    return {"runs": [run_summary(d) for d in runs], "baseline": baseline}


@app.get("/api/projects/{name}/runs/{run_id}")
def get_run(name: str, run_id: str):
    d = run_dir_of(project_dir(name), run_id)
    log = (d / "train.log")
    return {**run_summary(d), "status": read_status(d), "metrics": _metrics(d), "result": _json(d / "result.json"),
            "config": _json_yaml(d / "config.yaml"),
            "log": "\n".join(log.read_text(errors="replace").splitlines()[-30:]) if log.exists() else ""}


@app.post("/api/projects/{name}/runs")
def start_run(name: str, override: dict | None = None):
    p = project_dir(name)
    if not _built(p):
        raise HTTPException(409, "features not built: build them in the Features tab first")
    for d in (p / "runs").glob("*"):
        if (d / "status.json").exists() and read_status(d).get("state") in ("running", "starting"):
            raise HTTPException(409, f"run {d.name} is still running: stop it or wait")
    if _evolution_active(p):
        raise HTTPException(409, "an evolution cycle is running: stop it or wait")
    cfg = merge(config_of(p), override or {})
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{cfg['model']['type']}"
    d = p / "runs" / run_id
    d.mkdir(parents=True)
    (d / "override.json").write_text(json.dumps(override or {}))
    log = open(d / "train.log", "w")
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "nntools.cli", "train", str(p), "--run-dir", str(d),
         "--override", str(d / "override.json")],
        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (d / "status.json").write_text(json.dumps({"state": "starting", "pid": proc.pid, "started_at": time.time()}))
    threading.Thread(target=proc.wait, daemon=True).start()   # reap the child, no zombies
    return {"id": run_id}


@app.post("/api/projects/{name}/runs/{run_id}/stop")
def stop_run(name: str, run_id: str):
    d = run_dir_of(project_dir(name), run_id)
    (d / "STOP").write_text("")
    return {"ok": True}


# ------------------------------------------------------------------ evaluation
def _bt_params(params: dict | None) -> dict:
    p = params or {}
    return {"fee_bps": float(p.get("fee_bps", 10)), "slippage_bps": float(p.get("slippage_bps", 0)),
            "long_only": bool(p.get("long_only", False))}


@app.post("/api/projects/{name}/runs/{run_id}/backtest")
def run_backtest(name: str, run_id: str, params: dict | None = None):
    """Backtest of a finished run on the VALIDATION block (the test block is never used here)."""
    p = project_dir(name)
    d = run_dir_of(p, run_id)
    if not (d / "best.pt").exists():
        raise HTTPException(409, "run has no trained model yet")
    kw = _bt_params(params) | {"horizon": horizon_hours(config_of(p))}
    rows, pr = predict.predict_run(p, d, "validation")
    res = {"run": run_id, "block": "validation",
           "model": bt.evaluate(rows.index, rows["ret_next"].to_numpy(), pr, **kw)}
    rows2, pl = walkforward.logistic_predictions(p)
    res["logistic"] = bt.evaluate(rows2.index, rows2["ret_next"].to_numpy(), pl, **kw)
    (d / "backtest.json").write_text(json.dumps(res))
    return res


@app.get("/api/projects/{name}/runs/{run_id}/backtest")
def get_backtest(name: str, run_id: str):
    return _json(run_dir_of(project_dir(name), run_id) / "backtest.json")


@app.post("/api/projects/{name}/evaluations/walkforward")
def run_walkforward(name: str, params: dict | None = None):
    p = project_dir(name)
    if not _built(p):
        raise HTTPException(409, "features not built")
    q = params or {}
    return walkforward.run(p, fee_bps=float(q.get("fee_bps", 10)), rolling_years=int(q.get("rolling_years", 2)),
                           first_test=str(q.get("first_test", "2022-01-01")), threshold=float(q.get("threshold", 0.5)),
                           long_only=bool(q.get("long_only", False)))


@app.get("/api/projects/{name}/evaluations/walkforward")
def get_walkforward(name: str):
    return _json(project_dir(name) / "evaluations" / "walkforward.json")


# ------------------------------------------------------------------ out-of-sample probabilities
@app.get("/api/projects/{name}/predictions/summary")
def predictions_summary(name: str):
    return _json(oos.predictions_path(project_dir(name)).parent / "metrics.json")


@app.post("/api/projects/{name}/predictions/export")
def predictions_export(name: str, params: dict | None = None):
    p = project_dir(name)
    if not _built(p):
        raise HTTPException(409, "features not built")
    q = params or {}
    try:
        return oos.export(p, first_test=str(q.get("first_test", "2021-01-01")), include_test=bool(q.get("include_test", False)))
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/projects/{name}/predictions/latest")
def predictions_latest(name: str, n: int = Query(48, ge=1, le=500)):
    f = oos.predictions_path(project_dir(name))
    if not f.exists():
        raise HTTPException(404, "no predictions exported yet")
    df = pd.read_parquet(f).tail(n).iloc[::-1]
    return {"rows": [{"t": iso(t), "p_raw": round(float(r.p_raw), 4), "p_cal": round(float(r.p_cal), 4),
                      "y": None if pd.isna(r.y) else int(r.y)} for t, r in df.iterrows()]}


@app.get("/api/projects/{name}/predictions.csv")
def predictions_csv(name: str):
    f = oos.predictions_path(project_dir(name))
    if not f.exists():
        raise HTTPException(404, "no predictions exported yet")
    df = pd.read_parquet(f)
    df.index.name = "time"
    return Response(df.to_csv(), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={name}_p_up.csv"})


# ------------------------------------------------------------------ evolution cycle
def _evo_state(d: Path) -> dict | None:
    f = d / "state.json"
    if not f.exists():
        return None
    st = json.loads(f.read_text())
    if st.get("state") in ("running", "starting") and not _alive(st.get("pid")):
        st["state"] = "crashed"
    return st


def _evolution_active(p: Path) -> bool:
    return any((_evo_state(d) or {}).get("state") in ("running", "starting") for d in (p / "evolution").glob("*"))


def evo_dir_of(p: Path, evo_id: str) -> Path:
    d = p / "evolution" / evo_id
    if not RUN_ID.match(evo_id) or not (d / "state.json").exists():
        raise HTTPException(404, f"unknown evolution: {evo_id}")
    return d


@app.post("/api/projects/{name}/evolution")
def start_evolution(name: str, params: dict | None = None):
    p = project_dir(name)
    if not _built(p):
        raise HTTPException(409, "features not built")
    if _evolution_active(p):
        raise HTTPException(409, "an evolution cycle is already running")
    for d in (p / "runs").glob("*"):
        if (d / "status.json").exists() and read_status(d).get("state") in ("running", "starting"):
            raise HTTPException(409, f"run {d.name} is still running: stop it or wait")
    q = params or {}
    d = p / "evolution" / f"{datetime.now():%Y%m%d_%H%M%S}"
    d.mkdir(parents=True)
    args = [sys.executable, "-u", "-m", "nntools.cli", "evolve", str(p), "--evo-dir", str(d),
            "--generations", str(int(q.get("generations", 10))), "--children", str(int(q.get("children", 4))),
            "--margin", str(float(q.get("margin", 0.0005))), "--patience-gens", str(int(q.get("patience_gens", 5))),
            "--seed", str(int(q.get("seed", 1)))]
    if q.get("start_run"):
        if not RUN_ID.match(str(q["start_run"])):
            raise HTTPException(400, "bad start_run")
        args += ["--start-run", str(q["start_run"])]
    proc = subprocess.Popen(args, cwd=ROOT, stdout=open(d / "stdout.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    (d / "state.json").write_text(json.dumps({"id": d.name, "state": "starting", "pid": proc.pid, "started_at": time.time(),
                                              "children": [], "history": [], "params": q}))
    threading.Thread(target=proc.wait, daemon=True).start()
    return {"id": d.name}


@app.get("/api/projects/{name}/evolution")
def list_evolutions(name: str):
    p = project_dir(name)
    out = []
    for d in sorted((p / "evolution").glob("*"), reverse=True):
        st = _evo_state(d)
        if st:
            out.append({"id": st["id"], "state": st["state"], "generation": st.get("generation"), "params": st.get("params"),
                        "base_score": st.get("base_score"), "champion_score": (st.get("champion") or {}).get("score"),
                        "n_children": len(st.get("children", [])), "started_at": st.get("started_at"),
                        "tested": (d / "test_result.json").exists()})
    return out


@app.get("/api/projects/{name}/evolution/{evo_id}")
def get_evolution(name: str, evo_id: str):
    d = evo_dir_of(project_dir(name), evo_id)
    st = _evo_state(d)
    cur = st.get("current_run")
    if cur and (project_dir(name) / "runs" / cur / "status.json").exists():
        st["current"] = {"status": read_status(project_dir(name) / "runs" / cur), "metrics": _metrics(project_dir(name) / "runs" / cur)[-1:]}
    st["test_result"] = _json(d / "test_result.json")
    return st


@app.post("/api/projects/{name}/evolution/{evo_id}/stop")
def stop_evolution(name: str, evo_id: str):
    p = project_dir(name)
    d = evo_dir_of(p, evo_id)
    (d / "STOP").write_text("")
    cur = (_evo_state(d) or {}).get("current_run")
    if cur and (p / "runs" / cur).exists():
        (p / "runs" / cur / "STOP").write_text("")        # also end the epoch loop of the child being trained
    return {"ok": True}


@app.post("/api/projects/{name}/evolution/{evo_id}/test")
def evolution_test(name: str, evo_id: str):
    """Evaluates the champion on the TEST block (2026). Done once; later calls return the saved result."""
    p = project_dir(name)
    d = evo_dir_of(p, evo_id)
    if (_evo_state(d) or {}).get("state") in ("running", "starting"):
        raise HTTPException(409, "finish or stop the cycle before looking at the test block")
    return evolve.evaluate_champion_on_test(p, d)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
