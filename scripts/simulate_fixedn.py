"""Fixed-n and group-sequential comparators on the paths of simulate.py, and the cost of the hybrid certificate to stopping.
  python simulate_fixedn.py EXP [--pilot] [--shard k --nshards K] [--dynamic] [--out DIR]
EXP:
  null        joint null law of S_M (M = 1..4) at every grid point n <= 10240 (iid uniform pairs), 40 blocks of 5000 paths
  fixed       paths of the time experiment (same seeds; blocks 40..79 extend to R = 400, t5 b = 0.2: R = 200): exact
              infimum over slopes of S_M at every grid point n <= NFIX[cell], both directions
  cert        same paths: hybrid certificate, j -> k to the cell's nmax, k -> j to min(nmax, 4000); first certified n,
              exact sweeps, CPU seconds per direction
  fixedlevel  paths of the level experiment (same seeds, R = 1000): exact infimum of S_M at every grid point n <= 905
  statpilot   choice of the fixed-n statistic (S_M, M = 1..4, against rank HSIC), separate seeds: DIR/statpilot.txt
Raw files: DIR/<EXP>[_pilot]/c<cell>_b<block>.npz; finished blocks are skipped; blocks are assigned to shards by a
deterministic cost balance.
"""
import argparse, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from certify import fixedn as F, certificate as T
from certify.data import rank_data, draw_seed
import simulate as RB

ROOT_B = RB.ROOT
ALPHA = 0.05
MMAX = 4
NULL_NMAX = 10240
G_NULL = F.grid4(NULL_NMAX)

# largest fixed-n sample size per cell of the time experiment: the grid point at or above 0.8 times the 95th percentile of
# the hybrid certificate's stopping time (column 4 of the time experiment)
_Q95 = [459, 309, 443, 699, 1413, 1866, 981, 1549, 4729, 10693, 241, 207, 258, 380, 691, 508, 317, 519, 949, 2011]


def _nfix(q):
    g = F.grid4(NULL_NMAX)
    for n in g:
        if n >= 0.8 * q: return n
    return g[-1]


NFIX = [_nfix(q) for q in _Q95]
R_EXT = [200 if (c["law_j"], c["b"]) == ("t5", 0.2) else 400 for c in RB.TIME]
LEVEL_NMAX = 905


def cell_data(exp_id, ci, b, pilot, c, R, N):
    rng = np.random.default_rng(np.random.SeedSequence(ROOT_B, spawn_key=(exp_id, ci, b, int(pilot))))
    out = []
    for r in range(R):
        xj, xk = rank_data(c, rng, N); s = draw_seed(rng); out.append((xj, xk, s))
    return out


def fixed_path(xj, xk, ns):
    S = np.full((2, len(ns), MMAX), np.nan); res = 0; ok = True
    for d, (u, v) in enumerate(((xj, xk), (xk, xj))):
        for k, n in enumerate(ns):
            e = F.inf_stats(u[:n], v[:n], MMAX); S[d, k] = e["smooth"]; res += e["resyncs"]; ok &= e["ok"]
    return S, res, ok


# ---------------------------------------------------------------- kernels: return dict of arrays for one block
def k_null(b, pilot):
    B = 500 if pilot else 5000
    X = F.null_sim(G_NULL, B, 1000003 * (b + 1) + 7 * int(pilot), MMAX)
    return dict(S=X, ns=np.array(G_NULL))


def k_fixed(ci, b, pilot):
    c = RB.TIME[ci]; ns = F.grid4(NFIX[ci]); R = 5 if not pilot else 2
    D = cell_data(22, ci, b, pilot, c, R, c["nmax"])
    S = np.empty((R, 2, len(ns), MMAX)); res = np.zeros(R, np.int64); ok = np.zeros(R, bool); cpu = np.zeros(R)
    for r, (xj, xk, s) in enumerate(D):
        t0 = time.process_time(); S[r], res[r], ok[r] = fixed_path(xj, xk, ns); cpu[r] = time.process_time() - t0
    return dict(S=S, ns=np.array(ns), resyncs=res, ok=ok, cpu_path=cpu)


_PR = {}


def prior(N):
    if N not in _PR: _PR[N] = T.hybrid(N)
    return _PR[N]


def k_cert(ci, b, pilot):
    c = RB.TIME[ci]; N = c["nmax"]; nn = min(N, RB.NNULL); R = 5 if not pilot else 2; a2 = ALPHA / 2
    D = cell_data(22, ci, b, pilot, c, R, N); P, Q = prior(N), prior(nn)
    t = np.zeros((R, 2), np.int64); nex = np.zeros((R, 2), np.int64); cpu = np.zeros((R, 2)); wall = np.zeros((R, 2))
    for r, (xj, xk, s) in enumerate(D):
        w0 = time.perf_counter(); t0 = time.process_time(); o = T.one(xj, xk, [s, 0], P, a2)
        cpu[r, 0] = time.process_time() - t0; wall[r, 0] = time.perf_counter() - w0; t[r, 0], nex[r, 0] = o[0], o[1]
        w0 = time.perf_counter(); t0 = time.process_time(); o = T.one(xk[:nn], xj[:nn], [s, 1], Q, a2)
        cpu[r, 1] = time.process_time() - t0; wall[r, 1] = time.perf_counter() - w0; t[r, 1], nex[r, 1] = o[0], o[1]
    return dict(t=t, nex=nex, cpu_dir=cpu, wall_dir=wall, load1=np.array(os.getloadavg()[0]))


def k_level(ci, b, pilot):
    c = RB.LEVEL[ci]; ns = F.grid4(LEVEL_NMAX); R = 100 if not pilot else 4
    D = cell_data(21, ci, b, pilot, c, R, c["nmax"])
    S = np.empty((R, 2, len(ns), MMAX)); res = np.zeros(R, np.int64); ok = np.zeros(R, bool)
    for r, (xj, xk, s) in enumerate(D):
        S[r], res[r], ok[r] = fixed_path(xj, xk, ns)
    return dict(S=S, ns=np.array(ns), resyncs=res, ok=ok)


def statpilot(outd):
    """Power at alpha/2 of the slope-inverted test with S_M, M = 1..4, and with rank HSIC; 60 LiNGAM paths per cell."""
    ns = [40, 80, 160, 320]
    N0 = F.null_sim(ns, 20000, 11)
    cs = {n: [F.crit(N0[:, k, M], 0.025) for M in range(4)] for k, n in enumerate(ns)}
    ch = {n: F.crit(F.hsic_null(n, 4000, 12), 0.025) for n in ns}
    g = np.random.default_rng(99); L = ["cell, n: rejection rate for M = 1, 2, 3, 4 and rank HSIC (60 paths)"]
    for law, b in [("laplace", 0.5), ("t5", 1.0), ("uniform", 0.3), ("gumbel", 0.5), ("t5", 0.3), ("laplace", 0.2)]:
        c = dict(kind="lingam", law_j=law, law_k=law, b=b); rej = np.zeros((len(ns), 5)); R = 60
        for r in range(R):
            xj, xk = rank_data(c, g, max(ns))
            for k, n in enumerate(ns):
                e = F.inf_stats(xj[:n], xk[:n], 4, hsic=True)
                rej[k, :4] += e["smooth"] > np.array(cs[n]); rej[k, 4] += e["hsic"] > ch[n]
        for k, n in enumerate(ns): L.append(f"{law} b={b} n={n}: " + " ".join(f"{v:.2f}" for v in rej[k] / R))
    os.makedirs(outd, exist_ok=True)
    open(os.path.join(outd, "statpilot.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def jobs(exp, pilot):
    """(cell, block, cost estimate)."""
    J = []
    if exp == "null":
        J = [(0, b, 1.0) for b in range(2 if pilot else 40)]
    elif exp == "fixed":
        for ci in range(len(RB.TIME)):
            nb = 1 if pilot else R_EXT[ci] // 5
            J += [(ci, b, (NFIX[ci] / 1000.0) ** 2.1) for b in range(nb)]
    elif exp == "cert":
        for ci in range(len(RB.TIME)):
            nb = 1 if pilot else R_EXT[ci] // 5
            J += [(ci, b, _Q95[ci] / 1000.0) for b in range(nb)]
    elif exp == "fixedlevel":
        for ci in range(len(RB.LEVEL)):
            nb = 1 if pilot else 10            # R = 1000 per cell (the first 1000 paths of the level experiment)
            J += [(ci, b, 1.0) for b in range(nb)]
    return J


def assign(J, K):
    load = [0.0] * K; own = {}
    for j in sorted(range(len(J)), key=lambda i: (-J[i][2], i)):
        k = min(range(K), key=lambda s: (load[s], s)); own[j] = k; load[k] += J[j][2]
    return own


KERN = dict(fixed=k_fixed, cert=k_cert, fixedlevel=k_level)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["null", "fixed", "cert", "fixedlevel", "statpilot"]); ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dynamic", action="store_true", help="claim blocks through lock files instead of a fixed shard")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    if a.exp == "statpilot":
        statpilot(a.out); sys.exit()
    OUT = os.path.join(a.out, a.exp + ("_pilot" if a.pilot else "")); os.makedirs(OUT, exist_ok=True)
    # numba compilation outside the timed blocks
    xj, xk = np.random.default_rng(0).standard_normal((2, 60)); F.inf_stats(xj, xk, MMAX); F.null_sim([20, 24], 2, 1, MMAX)
    if a.exp == "cert":
        T.one(xj, xk, [1, 0], prior(200), 0.025)
    J = jobs(a.exp, a.pilot); own = assign(J, a.nshards); t_all = time.time()
    order = sorted(range(len(J)), key=lambda i: (-J[i][2], i)) if a.dynamic else range(len(J))
    for j in order:
        ci, b, _ = J[j]
        if not a.dynamic and own[j] != a.shard: continue
        f = os.path.join(OUT, f"c{ci:03d}_b{b:05d}.npz")
        if os.path.exists(f): continue
        if a.dynamic:                      # claim the block (atomic create); any number of workers
            try: os.close(os.open(f + ".claim", os.O_CREAT | os.O_EXCL))
            except FileExistsError: continue
        t0 = time.process_time()
        res = k_null(b, a.pilot) if a.exp == "null" else KERN[a.exp](ci, b, a.pilot)
        np.savez_compressed(f + ".tmp.npz", cpu=time.process_time() - t0, **res)
        os.replace(f + ".tmp.npz", f)
        if a.dynamic and os.path.exists(f + ".claim"): os.remove(f + ".claim")
        print(f"{a.exp} c{ci} b{b} {time.process_time() - t0:.0f} s", flush=True)
    print(f"{a.exp} shard {a.shard}/{a.nshards} wall {time.time() - t_all:.0f} s", flush=True)
