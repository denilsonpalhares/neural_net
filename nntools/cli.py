"""Command line: python -m nntools.cli download <project_dir>"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from nntools.data import binance


def main() -> None:
    p = argparse.ArgumentParser(prog="nntools")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download/update raw candles for a project")
    d.add_argument("project", type=Path)
    b = sub.add_parser("build", help="compute features, labels and splits for a project")
    b.add_argument("project", type=Path)
    bl = sub.add_parser("baseline", help="logistic-regression baseline (train -> validation)")
    bl.add_argument("project", type=Path)
    bl.add_argument("--test", action="store_true", help="also evaluate the test block (do this rarely)")
    tr = sub.add_parser("train", help="train the model of a project (train -> validation)")
    tr.add_argument("project", type=Path)
    tr.add_argument("--device", help="override config: auto | cpu | cuda")
    tr.add_argument("--run-dir", type=Path, help="folder of this run (default: runs/<timestamp>_<model>)")
    tr.add_argument("--override", type=Path, help="JSON file merged over config.yaml for this run only")
    wf = sub.add_parser("walkforward", help="walk-forward evaluation with a logistic model (never uses the test block)")
    wf.add_argument("project", type=Path)
    wf.add_argument("--fee-bps", type=float, default=10.0)
    ex = sub.add_parser("export-predictions", help="out-of-sample P(up) for every hour (walk-forward) + calibration")
    ex.add_argument("project", type=Path)
    ex.add_argument("--first-test", default="2021-01-01")
    ex.add_argument("--include-test", action="store_true", help="extend into the test block (2026): do this only at the end")
    ev = sub.add_parser("evolve", help="cycle: train -> measure on validation -> mutate -> train again")
    ev.add_argument("project", type=Path)
    ev.add_argument("--evo-dir", type=Path)
    ev.add_argument("--generations", type=int, default=10)
    ev.add_argument("--children", type=int, default=4)
    ev.add_argument("--margin", type=float, default=0.0005)
    ev.add_argument("--patience-gens", type=int, default=5)
    ev.add_argument("--seed", type=int, default=1)
    ev.add_argument("--start-run")
    args = p.parse_args()

    if args.cmd == "download":
        cfg = yaml.safe_load((args.project / "config.yaml").read_text())
        start = str(cfg["split"]["train"][0])
        m = binance.update(args.project, cfg["symbol"], cfg["interval"], start)
        print(f"{m['symbol']} {m['interval']}: {m['rows']} rows, "
              f"{m['first']} -> {m['last']}, new={m['downloaded_new']}, "
              f"duplicates={m['duplicates']}, gaps={len(m['gaps'])}")
        for g in m["gaps"]:
            print(f"  gap after {g['after']}: {g['missing']} candles missing")

    if args.cmd == "build":
        from nntools import dataset
        st = dataset.build(args.project)
        print(f"{st['n_features']} features, window {st['window']}h, purge {st['purge_hours']}h")
        for k, b in st["blocks"].items():
            print(f"  {k:10s} candles={b['candles']:6d} usable={b['usable']:6d} dead={b['dead_zone']:5d} "
                  f"trainable={b['trainable']:6d} up={b['up_rate'] and round(b['up_rate'], 3)}")

    if args.cmd == "baseline":
        from nntools import baseline_run
        res = baseline_run.run(args.project, args.test)
        for name, r in res["models"].items():
            for blk in [k for k in r if k in ("validation", "test")]:
                e = r[blk]
                t = {x["threshold"]: x for x in e["by_threshold"]}
                print(f"{name:16s} {blk:10s} n={e['n']} logloss={e['log_loss']:.4f} (const {e['log_loss_const']:.4f}) "
                      f"auc={e['auc'] and round(e['auc'], 3)} acc={t[0.5]['accuracy']:.3f} "
                      f"[{t[0.5]['ci_low']:.3f},{t[0.5]['ci_high']:.3f}] "
                      f"acc@0.55={t[0.55]['accuracy'] and round(t[0.55]['accuracy'], 3)} (n={t[0.55]['n']})")

    if args.cmd == "train":
        from nntools import trainer
        import json as _json
        from nntools.config import load_config, merge
        cfg = merge(load_config(args.project), _json.loads(args.override.read_text())) if args.override else None
        r = trainer.run(args.project, args.device, args.run_dir, cfg)
        e = r["validation"]
        t = {x["threshold"]: x for x in e["by_threshold"]}
        print(f"best epoch {r['best_epoch']}: val logloss {e['log_loss']:.4f} (const {e['log_loss_const']:.4f}) "
              f"auc {e['auc']:.3f} acc {t[0.5]['accuracy']:.3f} [{t[0.5]['ci_low']:.3f},{t[0.5]['ci_high']:.3f}] "
              f"acc@0.55 {t[0.55]['accuracy'] and round(t[0.55]['accuracy'], 3)} (n={t[0.55]['n']})")

    if args.cmd == "walkforward":
        from nntools import walkforward
        r = walkforward.run(args.project, args.fee_bps)
        print(f"{len(r['folds'])} quarterly folds, fee {args.fee_bps} bps/side, buy&hold {r['buy_hold']['return']*100:.1f}%")
        for k, o in r["overall"].items():
            print(f"  {k:10s} acc {o['acc']:.3f} [{o['ci_low']:.3f},{o['ci_high']:.3f}] auc {o['auc']:.3f} "
                  f"gross {o['backtest']['gross_return']*100:6.1f}% net {o['backtest']['net_return']*100:7.1f}% "
                  f"breakeven {o['backtest']['breakeven_bps']:.1f} bps")
        print("  fold       " + "  ".join(f"{s:>9s}" for s in ("fixed", "expanding", "rolling")) + "   (AUC)")
        for f in r["folds"]:
            print(f"  {f['start']}  " + "  ".join(f"{f['schemes'][s]['auc']:9.3f}" for s in ("fixed", "expanding", "rolling")))

    if args.cmd == "export-predictions":
        from nntools import oos
        m = oos.export(args.project, args.first_test, include_test=args.include_test)
        print(f"{m['hours']} hours {m['first']} -> {m['last']} ({m['labelled']} labelled), recalibration active from {m['calibrated_from']}")
        for name in ("all_hours", "calibrated_hours"):
            for k, s in m[name].items():
                print(f"  {name:16s} {k:4s} n={s['n']} logloss={s['log_loss']:.4f} (const {s['log_loss_const']:.4f}) auc={s['auc']:.3f} "
                      f"ece={s['ece']:.4f} slope={s['slope']:.2f} intercept={s['intercept']:+.3f} acc={s['acc']:.3f}")
        for y, v in m["by_year"].items():
            print(f"  {y}: raw ll={v['raw']['log_loss']:.4f} auc={v['raw']['auc']:.3f} slope={v['raw']['slope']:.2f} | "
                  f"cal ll={v['cal']['log_loss']:.4f} slope={v['cal']['slope']:.2f}  (const {v['raw']['log_loss_const']:.4f})")

    if args.cmd == "evolve":
        from nntools import evolve
        st = evolve.run(args.project, args.evo_dir, args.generations, args.children, args.margin, args.patience_gens, args.seed, args.start_run)
        print(f"{st['state']}: champion {st['champion']['run']} score {st['champion']['score']:.4f} (start {st['base_score']:.4f})")


if __name__ == "__main__":
    main()
