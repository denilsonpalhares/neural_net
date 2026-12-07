"""Evolution cycle: train -> measure on VALIDATION -> mutate -> train again.

Greedy hill-climbing over the model/training configuration:
  * start from the best existing run (or a given one); its score = mean validation log-loss over 3 seeds
  * each generation trains `children` mutants of the current champion (1-3 random changes each)
  * a child that beats the champion by `margin` on one seed is re-trained with 2 more seeds; it
    becomes champion only if the 3-seed mean still beats the champion by `margin`
    (validation has ~6k samples, so small differences are noise)
  * stops after `generations`, after `patience_gens` generations without a new champion, or on STOP
The TEST block (2026) is never used by the cycle. `evaluate_champion_on_test` reads it ONCE, at the end.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from nntools import dataset, predict, trainer
from nntools.eval.metrics import evaluate

CHANNELS = [[8], [16], [32], [16, 32], [32, 64], [64, 64], [16, 32, 64]]
WINDOWS = [6, 12, 24, 36, 48]
PARAMS = ["channels", "kernel", "dropout", "weight_decay", "lr", "window", "batch_size", "groups"]


def _round(x: float, n: int = 3) -> float:
    return float(f"{x:.{n}g}")


def signature(cfg: dict) -> str:
    """Identity of a config for de-duplication (the seed is not part of it)."""
    t = {k: v for k, v in cfg["train"].items() if k != "seed"}
    return hashlib.md5(json.dumps([cfg["model"], t, sorted(cfg["features"]["groups"])], sort_keys=True).encode()).hexdigest()


def mutate(cfg: dict, rng: random.Random, all_groups: list[str], max_window: int) -> tuple[dict, list[str]]:
    c, changes = copy.deepcopy(cfg), []
    for key in rng.sample(PARAMS, k=rng.choice([1, 1, 2, 3])):
        m, t = c["model"], c["train"]
        if key == "channels":
            new = rng.choice([x for x in CHANNELS if x != m["channels"]])
            changes.append(f"channels {m['channels']} -> {new}"); m["channels"] = new
        elif key == "kernel":
            new = rng.choice([k for k in (3, 5, 7) if k != m["kernel"]])
            changes.append(f"kernel {m['kernel']} -> {new}"); m["kernel"] = new
        elif key == "dropout":
            new = min(0.7, max(0.0, round(m["dropout"] + rng.choice([-0.2, -0.1, 0.1, 0.2]), 1)))
            if new != m["dropout"]:
                changes.append(f"dropout {m['dropout']} -> {new}"); m["dropout"] = new
        elif key == "weight_decay":
            new = _round(min(0.5, max(1e-3, t["weight_decay"] * 10 ** rng.uniform(-0.7, 0.7))))
            changes.append(f"weight_decay {t['weight_decay']:g} -> {new:g}"); t["weight_decay"] = new
        elif key == "lr":
            new = _round(min(3e-3, max(5e-5, t["lr"] * 10 ** rng.uniform(-0.5, 0.5))))
            changes.append(f"lr {t['lr']:g} -> {new:g}"); t["lr"] = new
        elif key == "window":
            opts = [w for w in WINDOWS if w <= max_window and w != m["window"]]
            if opts:
                new = rng.choice(opts); changes.append(f"window {m['window']} -> {new}"); m["window"] = new
        elif key == "batch_size":
            new = rng.choice([b for b in (128, 256, 512) if b != t["batch_size"]])
            changes.append(f"batch {t['batch_size']} -> {new}"); t["batch_size"] = new
        elif key == "groups":
            g = rng.choice(all_groups)
            cur = c["features"]["groups"]
            if g in cur and len(cur) > 1:
                c["features"]["groups"] = [x for x in cur if x != g]; changes.append(f"- group {g}")
            elif g not in cur:
                c["features"]["groups"] = [x for x in all_groups if x in cur or x == g]; changes.append(f"+ group {g}")
    return c, changes


def _write(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))     # YAML dates (split) are not JSON native
    tmp.replace(path)


def best_run(project: Path) -> str:
    best = None
    for d in (project / "runs").glob("*"):
        f = d / "result.json"
        if f.exists():
            ll = json.loads(f.read_text())["validation"]["log_loss"]
            if best is None or ll < best[0]:
                best = (ll, d.name)
    if best is None:
        raise RuntimeError("no finished run to start from: train one first")
    return best[1]


def run(project: Path, evo_dir: Path | None = None, generations: int = 10, children: int = 4,
        margin: float = 0.0005, patience_gens: int = 5, seed: int = 1, start_run: str | None = None) -> dict:
    project = Path(project)
    rng = random.Random(seed)
    stats = json.loads((dataset.processed_dir(project) / "stats.json").read_text())
    evo_dir = evo_dir or project / "evolution" / f"{datetime.now():%Y%m%d_%H%M%S}"
    evo_dir.mkdir(parents=True, exist_ok=True)
    logf = open(evo_dir / "evolve.log", "a", buffering=1)
    log = lambda *a: print(*a, file=logf)

    st = {"id": evo_dir.name, "state": "running", "pid": os.getpid(), "started_at": time.time(),
          "params": {"generations": generations, "children": children, "margin": margin,
                     "patience_gens": patience_gens, "seed": seed},
          "generation": 0, "phase": "starting", "current_run": None, "champion": None, "children": [], "history": []}
    save = lambda: (st.update(updated_at=time.time()), _write(evo_dir / "state.json", st))
    stopped = lambda: (evo_dir / "STOP").exists()

    def train(cfg: dict, tag: str, meta: dict) -> tuple[str, dict]:
        run_dir = project / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_evo_{tag}"
        while run_dir.exists():                                  # same-second name: never overwrite a run
            run_dir = run_dir.with_name(run_dir.name + "x")
        run_dir.mkdir(parents=True)
        (run_dir / "evolution.json").write_text(json.dumps({"evolution": evo_dir.name, **meta}))
        st.update(current_run=run_dir.name); save()
        res = trainer.run(project, run_dir=run_dir, cfg=cfg, log=log)
        return run_dir.name, res

    try:
        # ---- generation 0: the starting champion, scored over 3 seeds
        start = start_run or best_run(project)
        base = yaml.safe_load((project / "runs" / start / "config.yaml").read_text())
        base["train"]["epochs"] = min(int(base["train"].get("epochs", 60)), 60)
        base["train"]["patience"] = min(int(base["train"].get("patience", 8)), 10)
        seed0 = int(base["train"].get("seed", 42))
        st.update(phase="scoring the starting configuration (3 seeds)"); save()
        losses, runs_ = [], []
        for s in range(3):
            c = copy.deepcopy(base); c["train"]["seed"] = seed0 + s
            rid, res = train(c, f"g0s{s}", {"generation": 0, "parent": start, "mutation": ["start"], "seed": seed0 + s})
            losses.append(res["validation"]["log_loss"]); runs_.append(rid)
            if stopped():
                break
        champ = {"cfg": base, "losses": losses, "score": float(np.mean(losses)),
                 "run": runs_[int(np.argmin(losses))], "generation": 0}
        st.update(champion={**{k: champ[k] for k in ("losses", "score", "run", "generation")}, "cfg": base}, base_score=champ["score"])
        save()
        seen, stale = {signature(base)}, 0

        for g in range(1, generations + 1):
            if stopped():
                break
            st.update(generation=g); won = False
            for i in range(1, children + 1):
                if stopped():
                    break
                for _ in range(50):                       # find a config not tried before
                    cfg, changes = mutate(champ["cfg"], rng, stats["groups"], stats["window"])
                    if changes and signature(cfg) not in seen:
                        break
                seen.add(signature(cfg))
                st.update(phase=f"generation {g}, child {i}/{children}: {'; '.join(changes)}"); save()
                rid, res = train(cfg, f"g{g}c{i}", {"generation": g, "parent": champ["run"], "mutation": changes, "seed": seed0})
                v = res["validation"]
                rec = {"generation": g, "index": i, "run": rid, "parent": champ["run"], "mutation": changes,
                       "loss": v["log_loss"], "auc": v["auc"], "acc": v["by_threshold"][0]["accuracy"],
                       "best_epoch": res["best_epoch"], "confirmed": None, "accepted": False}
                st["children"].append(rec); save()
                if v["log_loss"] < champ["score"] - margin / 2 and not stopped():     # promising: confirm with 2 more seeds
                    ls, rs = [v["log_loss"]], [rid]
                    for s in (1, 2):
                        st.update(phase=f"generation {g}, child {i}: confirming with seed {seed0 + s}"); save()
                        c2 = copy.deepcopy(cfg); c2["train"]["seed"] = seed0 + s
                        r2, res2 = train(c2, f"g{g}c{i}s{s}", {"generation": g, "parent": champ["run"], "mutation": changes, "seed": seed0 + s})
                        ls.append(res2["validation"]["log_loss"]); rs.append(r2)
                    rec["confirmed"] = float(np.mean(ls))
                    if rec["confirmed"] < champ["score"] - margin:
                        champ = {"cfg": cfg, "losses": ls, "score": rec["confirmed"], "run": rs[int(np.argmin(ls))], "generation": g}
                        rec["accepted"], won = True, True
                        st["champion"] = {**{k: champ[k] for k in ("losses", "score", "run", "generation")}, "cfg": cfg}
                save()
            st["history"].append({"generation": g, "champion_score": champ["score"], "champion_run": champ["run"], "improved": won}); save()
            stale = 0 if won else stale + 1
            if stale >= patience_gens:
                log(f"stop: {patience_gens} generations without a new champion")
                break
        st.update(state="stopped" if stopped() else "finished", phase="done", current_run=None)
    except Exception as e:
        st.update(state="error", error=str(e), current_run=None)
        save()
        raise
    save()
    return st


def evaluate_champion_on_test(project: Path, evo_dir: Path) -> dict:
    """Reads the TEST block (2026) for the champion, against the logistic baseline. Computed once and cached."""
    out = evo_dir / "test_result.json"
    if out.exists():
        return json.loads(out.read_text())
    from nntools import walkforward
    project = Path(project)
    st = json.loads((evo_dir / "state.json").read_text())
    run_id = st["champion"]["run"]
    rows, p = predict.predict_run(project, project / "runs" / run_id, "test", drop_dead=False)
    y = rows["y"].to_numpy()
    rows2, pl = walkforward.logistic_predictions(project, "test")
    res = {"created_at": datetime.now().isoformat(timespec="seconds"), "champion_run": run_id, "n": int(len(y)),
           "champion": evaluate(y, p), "logistic": evaluate(rows2["y"].to_numpy(), pl),
           "champion_config": st["champion"]["cfg"], "validation_score": st["champion"]["score"]}
    _write(out, res)
    return res
