"""Run one experiment of the Section 8 design (certsim/design.py), sharded by blocks.
  python3 run_design.py EXP [--pilot] [--shard k --nshards K] [--cells 0,4,7]
Each block of replicates is seeded by SeedSequence(ROOT, spawn_key=(experiment id, cell, block, pilot flag)) and written to
out/design/<pilot|full>/EXP/c<cell>_b<block>.npz (raw array, cpu seconds, replicates); existing blocks are skipped (resume).
Shard k of K runs the blocks with block index = k mod K, so the result does not depend on K. Merge with merge.py.
Run under: source env.sh; nice -n 15 (one thread per process; launch one process per core)."""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certsim import design as DZ, experiments2 as X2

ap = argparse.ArgumentParser()
ap.add_argument("exp"); ap.add_argument("--pilot", action="store_true")
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--cells", default=None)
a = ap.parse_args()
E = DZ.DESIGN[a.exp]; kern = X2.KERNELS[E["kernel"]][0]
tag = "pilot" if a.pilot else "full"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "design", tag, a.exp); os.makedirs(OUT, exist_ok=True)
cells = range(len(E["cells"])) if a.cells is None else [int(c) for c in a.cells.split(",")]


def cell_for_run(c):
    c = dict(c)
    if a.pilot:
        if "nmax_pilot" in c: c["nmax"] = c["nmax_pilot"]
        c["R"] = c["R_pilot"]
    return c


# warm-up (numba compilation) outside the timed blocks, so that cpu per block is a cost measurement
_w = [cell_for_run(E["cells"][ci]) for ci in cells]
_w = [c for c in _w if c["R"] > 0]
if _w:
    cw = dict(_w[0]); cw["nmax"] = min(cw.get("nmax", 60), 60); cw["n"] = min(cw.get("n", 60), 60)
    kern(cw, np.random.default_rng(0), 1)
t_all = time.time()
for ci in cells:
    c = cell_for_run(E["cells"][ci]); R = c["R"]
    if R <= 0:
        continue
    B = E["block"]; nb = math.ceil(R / B)
    for b in range(nb):
        if b % a.nshards != a.shard:
            continue
        f = os.path.join(OUT, f"c{ci:03d}_b{b:05d}.npz")
        if os.path.exists(f):
            continue
        r = min(B, R - b * B)
        rng = np.random.default_rng(np.random.SeedSequence(DZ.ROOT, spawn_key=(E["id"], ci, b, int(a.pilot))))
        t0 = time.process_time(); raw = kern(c, rng, r); cpu = time.process_time() - t0
        np.savez_compressed(f + ".tmp.npz", raw=np.asarray(raw), cpu=cpu, R=r)
        os.replace(f + ".tmp.npz", f)
    print(f"{a.exp} cell {ci} done ({R} replicates)", flush=True)
print(f"{a.exp} shard {a.shard}/{a.nshards} wall {time.time() - t_all:.0f} s", flush=True)
