"""Counts, agreement with exact 95% intervals, family weights and comparator agreement for the 144 public pairs.
  python summarize_pairs.py OUTDIR      (reads OUTDIR/primary.csv and OUTDIR/alpha_half.csv of realdata.py)"""
import csv
import os
import sys
from collections import defaultdict

from scipy.stats import beta, binomtest

OUTD = sys.argv[1]
PRIM = os.path.join(OUTD, "primary.csv")
HALF = os.path.join(OUTD, "alpha_half.csv")
UN = {f"pr{i}" for i in list(range(56, 65)) + [73, 74, 75]}   # one UN data set: latitude of the capital and life expectancy
K = ("AGREE", "DISAGREE", "BOTH", "UNDECIDED")


def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def cp(a, n):
    lo = beta.ppf(.025, a, n - a + 1) if a else 0.0
    hi = beta.ppf(.975, a + 1, n - a) if a < n else 1.0
    return lo, hi


def agr(a, n, short=True):
    if n == 0:
        return "none decided"
    lo, hi = cp(a, n)
    if short:
        return f"{a / n:.2f} [{lo:.2f}, {hi:.2f}]"
    return f"{a}/{n} = {a / n:.3f} [{lo:.3f}, {hi:.3f}], binomial p vs 1/2 = {binomtest(a, n, .5).pvalue:.3f}"


# ---------------------------------------------------------------- rank certificate
T = {r["id"]: r for r in rows(PRIM)}
H = {r["id"]: r for r in rows(HALF)}
ids = [i for i in T if i != "flightsAll"]
assert len(ids) == 144 and set(ids) == set(H), (len(ids), len(H))
for i in ids:
    T[i]["half"] = H[i]["out_half"]
    assert H[i]["out_alpha"] == T[i]["out"], i
    tj, tk = int(H[i]["t_jk"]), int(H[i]["t_kj"])
    if tj > 0 and (tk <= 0 or tj < tk):
        T[i]["first_half"] = "AGREE"
    elif tk > 0 and (tj <= 0 or tk < tj):
        T[i]["first_half"] = "DISAGREE"
    elif tj > 0:
        T[i]["first_half"] = "tie"
    else:
        T[i]["first_half"] = "none"
fam_size = defaultdict(int)
for i in ids:
    fam_size[T[i]["fam"]] += 1
for i in ids:
    T[i]["w"] = 1 / fam_size[T[i]["fam"]]


def count(sub, col="half"):
    return [sum(T[i][col] == k for i in sub) for k in K]


def one_per_family(sub, col="half"):
    f = defaultdict(lambda: [0, 0])
    for i in sub:
        if T[i][col] == "AGREE":
            f[T[i]["fam"]][0] += 1
        elif T[i][col] == "DISAGREE":
            f[T[i]["fam"]][1] += 1
    a = sum(x > y for x, y in f.values())
    d = sum(y > x for x, y in f.values())
    t = sum(x == y and x > 0 for x, y in f.values())
    return a, d, t


N = {i: int(T[i]["N"]) for i in ids}
subsets = [
    ("All pairs", ids),
    ("Independent units (I)", [i for i in ids if T[i]["dep"] == "I"]),
    ("Dependent (T, S, C)", [i for i in ids if T[i]["dep"] != "I"]),
    ("Without the UN data set", [i for i in ids if i not in UN]),
    ("N<200", [i for i in ids if N[i] < 200]),
    ("200<=N<500", [i for i in ids if 200 <= N[i] < 500]),
    ("500<=N<2000", [i for i in ids if 500 <= N[i] < 2000]),
    ("2000<=N<=5000", [i for i in ids if N[i] >= 2000]),
]

print("rank certificate, alpha/2 per direction, 144 pairs,", len(fam_size), "families")
changed = [(i, T[i]["out"], T[i]["half"]) for i in ids if T[i]["out"] != T[i]["half"]]
print("changes against alpha per direction:", changed)
for name, sub in subsets:
    c = count(sub)
    print(f"{name:28s} {len(sub):4d} {c}  {agr(c[0], c[0] + c[1], False) if c[0] + c[1] else 'none'}")
w = [sum(T[i]["w"] for i in ids if T[i]["half"] == k) for k in K]
print("family weights", [round(v, 2) for v in w], "weighted agreement", round(w[0] / (w[0] + w[1]), 3))
a, d, t = one_per_family(ids)
print("one per family, all:", a, d, "ties", t, agr(a, a + d, False))
aI, dI, tI = one_per_family([i for i in ids if T[i]["dep"] == "I"])
print("one per family, class I:", aI, dI, "ties", tI, agr(aI, aI + dI, False))
aU, dU, tU = one_per_family([i for i in ids if i not in UN])
print("one per family, without UN:", aU, dU, "ties", tU, agr(aU, aU + dU, False))
print("UN pairs at alpha/2:", {i: T[i]["half"] for i in sorted(UN, key=lambda s: int(s[2:]))})

# comparators on all 144 pairs (they always decide)
for col, name in (("V", "Variance order"), ("PLR", "Pairwise likelihood ratio")):
    a = sum(T[i][col] == "AGREE" for i in ids)
    d = sum(T[i][col] == "DISAGREE" for i in ids)
    print(f"{name}: all pairs {agr(a, a + d, False)} (other outputs: {144 - a - d})")
dec = [i for i in ids if T[i]["half"] in K[:2]]
print("decided:", len(dec), "; certificate = PLR", sum(T[i]["PLR"] == T[i]["half"] for i in dec),
      "; = V", sum(T[i]["V"] == T[i]["half"] for i in dec),
      "; PLR agrees with accepted on decided", sum(T[i]["PLR"] == "AGREE" for i in dec),
      "; V agrees on decided", sum(T[i]["V"] == "AGREE" for i in dec))
print("  certificate != PLR:", [(i, T[i]["half"], T[i]["PLR"]) for i in dec if T[i]["PLR"] != T[i]["half"]])
print("  certificate != V:", [(i, T[i]["half"], T[i]["V"]) for i in dec if T[i]["V"] != T[i]["half"]])
a = sum(T[i]["first_half"] == "AGREE" for i in ids)
d = sum(T[i]["first_half"] == "DISAGREE" for i in ids)
print("first exclusion:", agr(a, a + d, False), "ties", sum(T[i]["first_half"] == "tie" for i in ids))
aI = sum(T[i]["first_half"] == "AGREE" for i in ids if T[i]["dep"] == "I")
dI = sum(T[i]["first_half"] == "DISAGREE" for i in ids if T[i]["dep"] == "I")
print("first exclusion, class I:", agr(aI, aI + dI, False))
bo = [i for i in ids if T[i]["half"] == "BOTH"]
print("BOTH share", round(len(bo) / 144, 3), "; BOTH among N>=2000:", sum(N[i] >= 2000 for i in bo), "of",
      sum(N[i] >= 2000 for i in ids), "; max N among single directions", max(N[i] for i in dec))
print("dependent pairs:", sum(T[i]["dep"] != "I" for i in ids))
print("single directions (id, out, dep, N, levels cause, levels effect, family):")
for i in sorted(dec, key=lambda s: (T[s]["half"], s)):
    print("  ", i, T[i]["half"], T[i]["dep"], N[i], T[i]["levj"], T[i]["levk"], T[i]["fam"])
few = [i for i in dec if min(int(T[i]["levj"]), int(T[i]["levk"])) < 20]
print("single directions with fewer than 20 distinct values in one variable:", [(i, T[i]["levj"], T[i]["levk"]) for i in few])
