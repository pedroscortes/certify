"""Merge the blocks of one experiment and write the summary table.
  python3 merge.py EXP [--pilot]   ->  out/design/<pilot|full>_EXP.csv (one row per cell; missing blocks are reported)"""
import argparse, csv, glob, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certsim import design as DZ, experiments2 as X2

ap = argparse.ArgumentParser(); ap.add_argument("exp"); ap.add_argument("--pilot", action="store_true"); a = ap.parse_args()
E = DZ.DESIGN[a.exp]; summ = X2.KERNELS[E["kernel"]][1]; tag = "pilot" if a.pilot else "full"
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "design", tag, a.exp)
rows, missing = [], 0
for ci, c0 in enumerate(E["cells"]):
    c = dict(c0)
    if a.pilot:
        c["R"] = c["R_pilot"]
        if "nmax_pilot" in c: c["nmax"] = c["nmax_pilot"]
    if c["R"] <= 0:
        continue
    nb = math.ceil(c["R"] / E["block"]); fs = [os.path.join(D, f"c{ci:03d}_b{b:05d}.npz") for b in range(nb)]
    have = [f for f in fs if os.path.exists(f)]
    if len(have) < nb:
        missing += nb - len(have)
    if not have:
        continue
    zs = [np.load(f) for f in have]
    raw = np.concatenate([z["raw"] for z in zs]); cpu = float(sum(z["cpu"] for z in zs))
    desc = {k: (v if not isinstance(v, (list, tuple)) else str(v)) for k, v in c.items() if k not in ("R_pilot", "work", "nmax_pilot")}
    row = dict(cell=ci, **desc, blocks=f"{len(have)}/{nb}", cpu_s=round(cpu, 1)); row.update(summ(c, raw)); rows.append(row)
out = os.path.join(os.path.dirname(D), f"{tag}_{a.exp}.csv")
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))); w.writeheader()
    w.writerows([{k: (f"{v:.5g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in rows])
print(f"wrote {out}: {len(rows)} cells, {missing} blocks missing")
