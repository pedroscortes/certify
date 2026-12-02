"""Full design of the simulation study.

Each experiment: kernel (experiments2.KERNELS), list of cells, replicates R (full) and R_pilot, block size (replicates per
seeded block; shards take whole blocks, so results do not depend on the number of shards), work per replicate (for the
cost model, in kernel units: steps for path kernels, 1 for fixed-n draws, n^2 for the rank certificate) and the Monte Carlo
target that fixed R. Seeds: SeedSequence(ROOT, spawn_key=(experiment id, cell index, block index)).
Experiments i, ii, iii, iv, level and claims of config.FULL (two-node certificate and its comparators) are
part of the study and are run by run.py; they are listed in OLD with their measured cost (README: about 5 core-hours).

Monte Carlo targets (stated, binomial or CLT):
  error and level near 0.05: R = 12000 gives se 0.002; coverage near 0.95 or above: R = 4000 gives se at most 0.0035;
  mean times with coefficient of variation 0.5 to 1: R = 3000 gives a relative se of 1 to 2 percent (R = 1000: 1.6 to 3;
  R = 300: 3 to 6 percent, used only where one path costs minutes); diameters (CV under 0.3): R = 4000, relative se 0.5 percent.
"""
import math

ROOT = 20261126
ALPHA = 0.05


def _KE(b):
    return math.log(math.cosh(math.log1p(b * b)))


# ---------------------------------------------------------------- 11 Theorem E: times (two-variable test, null {A <= 1 or no edge})
# mean gated times from pilot runs (b = 2 ... 0.05): used only as work per replicate in the cost model
_TE = {2: 9, 1: 29, 0.5: 253, 0.3: 1869, 0.2: 7655, 0.1: 86000, 0.05: 1.16e6}
thmE_time = []
for b, R in ((2, 3000), (1, 3000), (0.5, 3000), (0.3, 3000), (0.2, 2000), (0.1, 1000), (0.05, 300)):
    thmE_time.append(dict(truth="fwd", b=b, mode="time", gate="J", centre=False, nmax=int(80 / _KE(b)) + 2000, R=R,
                          R_pilot={2: 400, 1: 400, 0.5: 300, 0.3: 150, 0.2: 60}.get(b, 0), work=_TE[b]))
for b in (1, 0.5, 0.3):   # unknown mean (centred, df n - 1) with the gate of Theorem A as printed
    thmE_time.append(dict(truth="fwd", b=b, mode="time", gate="J", centre=True, nmax=int(80 / _KE(b)) + 2000, R=3000,
                          R_pilot={1: 300, 0.5: 200, 0.3: 0}[b], work=_TE[b]))
for b, r in ((0.5, 1.2), (0.5, 0.8), (0.8, 0.5)):   # forward truths off the equal-variance curve (A > 1): power through branch 1
    thmE_time.append(dict(truth="fwd", b=b, ratio=r, mode="time", gate="J", centre=False, nmax=200000, R=2000, R_pilot=0, work=600))

# ---------------------------------------------------------------- 12 Theorem E: level (truths in the null, every n to 20000)
thmE_level = [dict(truth="rev", a=a, A=A, mode="level", gate="J", centre=False, nmax=20000, R=12000, R_pilot=300 if (a, A) in ((0.0, 1.0), (0.5, 1.0), (5.0, 1.0)) else 0, work=20000)
              for a, A in ((0.0, 1.0), (0.1, 1.0), (0.3, 1.0), (0.5, 1.0), (2.0, 1.0), (5.0, 1.0), (0.3, 0.9), (-0.5, 0.99), (0.02, 1.0))]
thmE_level += [dict(truth="fwd", b=0.0, ratio=r, mode="level", gate="J", centre=False, nmax=20000, R=12000, R_pilot=300 if r in (1.0, 2.0) else 0, work=20000)
               for r in (1.0, 1.1, 1.5, 2.0, 0.5)]
thmE_level += [dict(truth="rev", a=0.3, A=1.0, mode="level", gate="J", centre=True, nmax=20000, R=12000, R_pilot=0, work=20000)]

# ---------------------------------------------------------------- 13 Theorem A report (Gaussian, unknown mean, n <= 10^4)
reportA = [dict(truth=t, **p, nmax=10000, R=12000, R_pilot=200, work=10000) for t, p in (
    ("fwd", dict(b=0.5)), ("rev", dict(a=0.5, A=1.0)), ("fwd", dict(b=0.0)), ("fwd", dict(b=0.0, ratio=2.0)),
    ("fwd", dict(b=0.3, ratio=0.81)), ("fwd", dict(b=0.5, ratio=2.0)), ("fwd", dict(b=0.5, ratio=1 / 1.5)), ("rev", dict(a=0.05, A=2.0)))]

# ---------------------------------------------------------------- 14 robust bound, corrected default, laws NOT used for tuning
_untuned = [("gauss", "logistic"), ("gumbel", "gauss"), ("gauss", "gumbel"), ("t6", "t6"), ("beta25", "gauss"), ("gauss", "chi2_8"),
            ("skewmix", "t6"), ("triang", "weib1.5"), ("gauss", "weib1.5"), ("weib1.5", "weib1.5"), ("logistic", "t6"), ("chi2_8", "chi2_8")]
robust = []
for rule in ("R1", "R3"):
    for k, e in _untuned:
        robust.append(dict(rule=rule, law_k=k, law_e=e, dep="none", nmax=20000, R=3000, R_pilot=300 if (k, e) in _untuned[:6] else 0, work=20000))
    for dep in ("elliptical_t8", "hetero"):
        robust.append(dict(rule=rule, law_k="gauss", law_e="gauss", dep=dep, nmax=20000, R=3000, R_pilot=300, work=20000))
    for k, e in (("gauss", "gauss"), ("gauss", "t5")):    # tuned pairs
        robust.append(dict(rule=rule, law_k=k, law_e=e, dep="none", nmax=20000, R=3000, R_pilot=300, work=20000))

# ---------------------------------------------------------------- 15 ancestral certificate, d = 3
ST = 0.8
_types = {
    "isolated 0>1": (lambda b: [(0, 1, b)], (0, 1)),
    "chain 0>1>2, weak 1>2 (uncovered)": (lambda b: [(0, 1, ST), (1, 2, b)], (1, 2)),
    "triangle, weak covered 1>2": (lambda b: [(0, 1, ST), (0, 2, ST), (1, 2, b)], (1, 2)),
    "collider 0>2<1, weak 1>2": (lambda b: [(0, 2, ST), (1, 2, b)], (1, 2)),
    "chain both weak, claim (0,2)": (lambda b: [(0, 1, b), (1, 2, b)], (0, 2)),
    "triangle, weak redundant 0>2, claim (0,2)": (lambda b: [(0, 1, ST), (1, 2, ST), (0, 2, b)], (0, 2)),
}
_TA = {1: 60, 0.5: 750, 0.25: 13500, 0.15: 115000}       # order-mixture mean times (pilot estimates)
anc = []
for name, (ed, tg) in _types.items():
    for b, R in ((1, 1000), (0.5, 1000), (0.25, 500), (0.15, 300)):
        anc.append(dict(name=name, edges=ed(b), target=tg, b=b, mode="time", numerator="order", nmax=int(4 * _TA[b]) + 2000, R=R,
                        R_pilot=60 if (b in (1, 0.5) and name in ("isolated 0>1", "chain 0>1>2, weak 1>2 (uncovered)")) else 0,
                        work=_TA[b] if "redundant" not in name else 150))
for name, ed in (("independent", []), ("one weak edge 0.1", [(0, 1, 0.1)]), ("chain 0.8", [(0, 1, .8), (1, 2, .8)]),
                 ("collider", [(0, 2, .8), (1, 2, .8)]), ("triangle", [(0, 1, .8), (1, 2, .8), (0, 2, .5)]),
                 ("cancelling triangle", [(0, 1, .8), (1, 2, .8), (0, 2, -.64)])):
    anc.append(dict(name="null: " + name, edges=ed, target=(0, 1), mode="level", numerator="order", nmax=30000, R=2000,
                    R_pilot=100 if name in ("independent", "chain 0.8") else 0, nmax_pilot=2000, work=30000))

# ---------------------------------------------------------------- 16, 17 effect range T4 (scale-free prior, centring), d = 2 and 3
def _d3_truths(n):
    k = n ** -0.25
    return {"all_zero": [], "weak_edge_k1": [((0, 2), k)], "weak_edge_k2": [((0, 2), 2 * k)],
            "weak_chain_k1": [((0, 1), k), ((1, 2), k)], "weak_complete_k1": [((0, 1), k), ((1, 2), k), ((0, 2), k)],
            "strong": [((0, 1), .8), ((1, 2), .8), ((0, 2), .5)], "strong_reversed": [((2, 1), .8), ((1, 0), .8), ((2, 0), .5)],
            "cancelled_strong": [((0, 1), .8), ((1, 2), .8), ((0, 2), -.64)]}


def _d2_truths(n):
    k = n ** -0.25
    return {"zero": [], "b_k1": [((0, 1), k)], "b_k2": [((0, 1), 2 * k)], "b_0.5": [((0, 1), 0.5)], "b_1": [((0, 1), 1.0)]}


range_fixed = []
for n in (200, 1000, 10**4, 10**5):
    for nm, ed in _d3_truths(n).items():
        range_fixed.append(dict(d=3, truth=nm, edges=ed, n=n, centre=True, R=4000,
                                R_pilot=1000 if (n <= 10**4 and nm in ("all_zero", "weak_edge_k1", "strong", "cancelled_strong")) else 0, work=1))
    for nm, ed in _d2_truths(n).items():
        range_fixed.append(dict(d=2, truth=nm, edges=ed, n=n, centre=True, R=4000, R_pilot=1000 if (n <= 10**4 and nm in ("zero", "b_k1", "b_1")) else 0, work=1))
for n in (1000, 10**4):     # unequal variances: an empty set rejects the class (counted apart from width)
    for sc in ((3, 1, 1), (1, 1, 1 / 3), (1.2, 1, 1), (1, 1, 1.2)):
        range_fixed.append(dict(d=3, truth="strong, node scales " + str(sc), edges=_d3_truths(n)["strong"], node_scale=list(sc), n=n, centre=True,
                                R=4000, R_pilot=1000 if n == 1000 else 0, work=1))
    for sc in ((1.2, 1), (1, 1.2), (1, 2)):
        range_fixed.append(dict(d=2, truth="b_0.5, node scales " + str(sc), edges=[((0, 1), 0.5)], node_scale=list(sc), n=n, centre=True,
                                R=4000, R_pilot=1000 if n == 1000 else 0, work=1))
for n in (10**6, 10**7, 10**8):   # rate: worst case over kappa for three families (fixed n draws are O(1))
    for kap in (0.5, 1, 1.5, 2, 2.5, 3):
        k = kap * n ** -0.25
        for fam, ed in (("single", [((0, 2), k)]), ("complete", [((0, 1), k), ((1, 2), k), ((0, 2), k)]), ("confounded", [((1, 0), k), ((1, 2), k), ((0, 2), k)])):
            range_fixed.append(dict(d=3, truth=f"rate {fam} kappa {kap}", edges=ed, n=n, centre=True, R=1000, R_pilot=0, work=1))

range_paths = [dict(d=3, truth=nm, edges=_d3_truths(1000)[nm], nmax=10**4, looks=61, R=2000, R_pilot=100 if nm == "strong" else 0, work=61)
               for nm in ("strong", "weak_complete_k1", "cancelled_strong", "all_zero")]
range_paths += [dict(d=2, truth=nm, edges=_d2_truths(1000)[nm], nmax=10**4, looks=61, R=2000, R_pilot=100 if nm == "b_0.5" else 0, work=61)
                for nm in ("b_0.5", "b_k2", "zero")]

# ---------------------------------------------------------------- 18 rank certificate (unknown error laws)
rank = []
for lj, lk in (("gauss", "gauss"), ("t5", "t5"), ("laplace", "laplace"), ("uniform", "uniform"), ("exp", "exp"), ("gumbel", "gumbel"), ("cauchy", "cauchy"), ("laplace", "gauss")):
    for a in (0.0, 0.5, 2.0):
        rank.append(dict(kind="reversed", law_j=lj, law_k=lk, b=a, nmax=1000, R=1000, R_pilot=30 if (lj, a) in (("laplace", 0.5), ("gauss", 0.5)) else 0, nmax_pilot=400, work=1000**2))
_RT = {("laplace", 1): 160, ("laplace", 0.5): 210, ("laplace", 0.3): 340, ("laplace", 2): 216, ("uniform", 1): 129, ("uniform", 0.5): 147, ("exp", 1): 63, ("exp", 0.3): 133,
       ("t5", 1): 454, ("t5", 0.3): 1951, ("gumbel", 1): 161, ("gumbel", 0.3): 532, ("logistic", 1): 867, ("logistic", 0.5): 1863}
for (law, b), t in _RT.items():
    rank.append(dict(kind="lingam", law_j=law, law_k=law, b=b, nmax=6000, R=400, R_pilot=12 if (law, b) in (("laplace", 1), ("uniform", 0.5)) else 0, nmax_pilot=1500, work=(3 * t) ** 2))
for kind, b in (("tanh", 0), ("quadratic", 0.15), ("quadratic", 0.4), ("hetero", 0.3), ("hetero", 0.8), ("gauss_confounder", 0)):
    rank.append(dict(kind=kind, b=b, nmax=2000, R=200, R_pilot=8 if kind in ("gauss_confounder", "tanh") else 0, nmax_pilot=1500, work=2000**2))
for unit, mode in ((1.0, "none"), (1.0, "null-response"), (1.0, "both"), (0.5, "none"), (0.5, "null-response")):
    rank.append(dict(kind="rounded_gauss", b=1.0, unit=unit, dequantise=mode, nmax=1000, R=200, R_pilot=8 if unit == 1.0 else 0, nmax_pilot=800, work=1000**2))

DESIGN = {
    "thmE_time": dict(id=11, kernel="thmE", cells=thmE_time, block=100, mc="mean time: relative se 1 to 2 percent (b >= 0.2), 3 to 6 percent (b <= 0.1)"),
    "thmE_level": dict(id=12, kernel="thmE", cells=thmE_level, block=500, mc="error near 0.05: se 0.002 (R = 12000); every n to 20000"),
    "reportA": dict(id=13, kernel="reportA", cells=reportA, block=500, mc="wrong direction at r >= r0 and joint error of the four displayed bounds: se 0.002"),
    "robust": dict(id=14, kernel="robust", cells=robust, block=300, machine="server", mc="level near 0.05: se 0.004 (R = 3000) on 12 untuned law pairs and 2 dependent pairs"),
    "anc": dict(id=15, kernel="anc", cells=anc, block=50, mc="mean time: relative se 2 to 5 percent; false claims: se under 0.002 near 0"),
    "range_fixed": dict(id=16, kernel="range_fixed", cells=range_fixed, block=500, mc="coverage se under 0.0035, diameter relative se under 0.5 percent, empty share se under 0.008"),
    "range_paths": dict(id=17, kernel="range_paths", cells=range_paths, block=100, mc="miss rate at any of 61 looks: se 0.005 near 0.05"),
    "rank": dict(id=18, kernel="rank", cells=rank, block=10, machine="server", mc="level: se 0.007 at 0.05 (R = 1000); mean time: relative se 4 to 6 percent (R = 400); misspecification and rounding rows: se 0.035"),
}

OLD = dict(note="config.FULL via run.py (two-node certificate, comparators); README estimate", core_hours=5.0, machine="laptop")

# machine split: experiments marked machine='server' (Theorem C level runs and the rank certificate, whose n^2 cost model is the
# crudest) and any other cell above this estimated cost (core-hours) go to the lab server
SERVER_THRESHOLD_H = 0.5
