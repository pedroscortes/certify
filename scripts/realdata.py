"""Rank certificate on the public cause-effect pairs built by pairs.py.
  python realdata.py MODE PAIRS.npz OUTDIR [hybrid|implemented] [ID,ID,...]
MODE:
  primary  alpha per direction on N = min(n, 5000) rows in a fixed random order, with the variance order (V), the sign of the
           pairwise likelihood ratio (PLR) and HSIC p-values of both residual models (first 1000 rows)
  order    the same rows in recorded order
  log      log scale, pairs with positive values
  seeds    four further row orders and seeds, pairs with N <= 2000 or with a single direction in primary, order or log
  half     alpha/2 per direction on the primary rows and uniforms (out_alpha: the primary output at alpha, if present)
Writes OUTDIR/<MODE>.csv (alpha_half.csv for half)."""
import csv, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from numba import njit
from certify import pair as L

MODE, PAIRS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
PR = sys.argv[4] if len(sys.argv) > 4 else "hybrid"; assert PR in ("hybrid", "implemented"); L.PRIOR = PR
ONLY = set(sys.argv[5].split(",")) if len(sys.argv) > 5 else None     # optional subset of pair ids (seeds keep the pair index)
os.makedirs(OUT, exist_ok=True)
Z = np.load(PAIRS, allow_pickle=False)
INFO = json.loads(str(Z["info"])); NMAX = 5000; S0 = 20261125


def rows(n, s, orig=False):
    p = np.random.default_rng([S0, s]).permutation(n)[:NMAX]; return np.sort(p) if orig else p


@njit(cache=True)
def gram(x):
    n = x.size; d = np.empty((n, n))
    for i in range(n):
        for j in range(n): d[i, j] = abs(x[i] - x[j])
    m = np.median(d.ravel())
    if m == 0.0: m = d.mean()
    return np.exp(-d * d / (2 * m * m))


@njit(cache=True)
def hs(K, L, p):
    n = K.shape[0]; s = 0.
    for i in range(n):
        for j in range(n): s += K[i, j] * L[p[i], p[j]]
    return s


def hsic_p(x, y, g, B=199):
    K = gram(x); L_ = gram(y); n = len(x); L_ = L_ - L_.mean(0) - L_.mean(1)[:, None] + L_.mean(); o = hs(K, L_, np.arange(n))
    return (1 + sum(hs(K, L_, g.permutation(n)) >= o for _ in range(B))) / (B + 1)


def res(y, x): x = x - x.mean(); y = y - y.mean(); return y - x * (x @ y) / (x @ x)
def std(u): return (u - u.mean()) / u.std()
def H(u): u = std(u); return .5 * (1 + np.log(2 * np.pi)) - 79.047 * (np.logaddexp(u, -u).mean() - np.log(2) - .37457)**2 - 7.4129 * ((u * np.exp(-u * u / 2)).mean())**2
def plr(x, y): return H(y) + H(res(x, y)) - H(x) - H(res(y, x))


def comparators(x, y, xa, ya):
    o = {}; o["V"] = "AGREE" if y.var() > x.var() else "DISAGREE"; o["PLR"] = "AGREE" if plr(xa, ya) > 0 else "DISAGREE"; o["PLR_val"] = plr(xa, ya)
    m = min(len(x), 1000); u, v = std(x[:m]), std(y[:m]); g = np.random.default_rng([S0, 99])
    a, b = hsic_p(v, res(u, v), g), hsic_p(u, res(v, u), g)
    o["p_Rk"], o["p_Rj"] = a, b; o["HSIC"] = {(1, 0): "AGREE", (0, 1): "DISAGREE", (1, 1): "BOTH", (0, 0): "UNDECIDED"}[(int(a <= .05), int(b <= .05))]; return o


def single(path):
    return {r["id"] for r in csv.DictReader(open(path)) if r["out"] in ("AGREE", "DISAGREE")} if os.path.exists(path) else set()


if MODE == "seeds":
    sv = set()
    for f in ("primary", "order", "log"): sv |= single(os.path.join(OUT, f + ".csv"))
if MODE == "half":
    F = open(os.path.join(OUT, "alpha_half.csv"), "w", newline=""); W = csv.writer(F); W.writerow(["id", "dep", "N", "out_half", "out_alpha", "t_jk", "t_kj", "secs"])
    A = {r["id"]: r for r in csv.DictReader(open(os.path.join(OUT, "primary.csv")))} if os.path.exists(os.path.join(OUT, "primary.csv")) else {}
    for i, inf in enumerate(INFO):
        if inf["id"] == "flightsAll" or (ONLY and inf["id"] not in ONLY): continue
        t0 = time.time(); xa, ya = Z[f"x{i}"], Z[f"y{i}"]; p = rows(len(xa), 0)
        r = L.both(xa[p], ya[p], [S0, 0, i], final=False, alpha=0.025)
        W.writerow([inf["id"], inf["dep"], len(p), r["out"], A.get(inf["id"], {}).get("out", "NA"), r["t_jk"], r["t_kj"], round(time.time() - t0, 1)]); F.flush()
    print("half done", flush=True); sys.exit()
F = open(os.path.join(OUT, MODE + ".csv"), "w", newline=""); W = None; t00 = time.time()


def put(r):
    global W
    if W is None: W = csv.DictWriter(F, fieldnames=list(r)); W.writeheader()
    W.writerow({k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()}); F.flush()


for i, inf in enumerate(INFO):
    if ONLY and inf["id"] not in ONLY: continue
    xa, ya = Z[f"x{i}"], Z[f"y{i}"]; n = len(xa); t0 = time.time()
    base = dict(id=inf["id"], fam=inf["fam"], dep=inf["dep"], src=inf["src"], meta=inf["meta"], n=n, N=min(n, NMAX), levj=np.unique(xa).size, levk=np.unique(ya).size)
    if MODE == "primary":
        p = rows(n, 0); r = L.both(xa[p], ya[p], [S0, 0, i])
        ex = dict(R2=float(np.corrcoef(xa[p], ya[p])[0, 1]**2), tiej=1 - np.unique(xa[p]).size / len(p), tiek=1 - np.unique(ya[p]).size / len(p))
        put({**base, **ex, **r, **comparators(xa[p], ya[p], xa, ya), "secs": time.time() - t0})
    elif MODE == "order":
        p = rows(n, 0, True); put({**base, **L.both(xa[p], ya[p], [S0, 0, i]), "secs": time.time() - t0})
    elif MODE == "log":
        p = rows(n, 0); x, y = xa[p], ya[p]
        if (x > 0).all() and (y > 0).all(): put({**base, **L.both(np.log(x), np.log(y), [S0, 0, i]), "PLR": "AGREE" if plr(np.log(x), np.log(y)) > 0 else "DISAGREE", "secs": time.time() - t0})
    elif MODE == "seeds":
        if min(n, NMAX) > 2000 and inf["id"] not in sv: continue
        for s in (1, 2, 3, 4):
            p = rows(n, s); put({**base, "s": s, **L.both(xa[p], ya[p], [S0, s, i]), "secs": time.time() - t0})
print(MODE, PR, "done", round(time.time() - t00), "s", flush=True)
