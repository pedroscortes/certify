"""python3 run.py EXP [--full] [--shard k]   with EXP in i, ii, level, iii, iv, claims, all. Writes out/<config>_<EXP>[_shard].csv and .npz"""
import argparse, csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import certsim
from certsim import config as cfg, experiments as E

ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--full", action="store_true"); ap.add_argument("--shard", type=int, default=0)
a = ap.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"); os.makedirs(OUT, exist_ok=True)


def save(name, rows):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])


for e in (cfg.EXP_ID if a.exp == "all" else [a.exp]):
    tag = f"{'full' if a.full else 'pilot'}_{e}" + (f"_{a.shard}" if a.shard else ""); t0, c0 = time.time(), time.process_time()
    rows, raw = getattr(E, "exp_" + e)((cfg.FULL if a.full else cfg.PILOT)[e], a.shard)
    save(tag, rows)
    if raw:
        np.savez_compressed(os.path.join(OUT, tag + "_raw.npz"), **raw)
    if e == "ii":
        save(tag.replace("_ii", "_vi"), E.exp_vi(rows))
    if e == "iv":
        save(tag.replace("_iv", "_vi_unequal"), E.exp_vi_unequal(raw, max((cfg.FULL if a.full else cfg.PILOT)[e]["n"])))
    print(e, f"wall {time.time() - t0:.0f} s, cpu {time.process_time() - c0:.0f} s", flush=True)
