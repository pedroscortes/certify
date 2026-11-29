"""Builds the 145 public cause-effect pairs (144 counted, plus flightsAll) from the downloaded source files.
  python pairs.py DATA OUT.npz
DATA holds the public files (the accepted cause is x, the accepted effect y):
  tuebingen/pairs.zip, tuebingen/pairmeta.txt            Tuebingen cause-effect pairs
  rd/{engel,BudgetUK,Davis,ilri.sheep,birthwt,PearsonLee,nycflights,cps_mixtape,PSID7682,bechdel}.csv   Rdatasets
  uci/student/student-{mat,por}.csv, uci/actg.csv, uci/energy/energydata_complete.csv                  UCI repository
  uscrn/<station>-<year>.txt                             NOAA USCRN daily01 (CO_Boulder_14_W, NE_Lincoln_8_ENE, GA_Newton_8_W; 2012-2019)
  usgs/<site>.rdb                                        USGS NWIS daily discharge
  fred/wti.csv, fred/gas.csv                             FRED WCOILWTICO, GASREGW
  lt_interventions_standard_v1/uniform_reference.csv     Causal Chambers light tunnel
"""
import hashlib, io, json, os, sys, zipfile
import numpy as np
import pandas as pd


def tuebingen_zip(D):
    Z = os.path.join(D, "tuebingen", "pairs.zip"); assert hashlib.sha256(open(Z, "rb").read()).hexdigest().startswith("c1bc9cd2")
    return zipfile.ZipFile(Z)


def same_unit_pairs(D, zf):
    """Pairs recorded in one unit or in units with an exact conversion."""
    def rd(f, **k): return pd.read_csv(os.path.join(D, "rd", f), **k)
    out = []; notes = []

    def add(id, fam, tier, dep, x, y, log=False):
        z = np.c_[np.asarray(x, float), np.asarray(y, float)]; z = z[np.isfinite(z).all(1)]
        u = [np.unique(z[:, i]).size for i in (0, 1)]
        if len(z) < 101 or min(u) < 15: notes.append(f"{id}: excluded (n={len(z)}, distinct={u})"); return
        out.append(dict(id=id, fam=fam, tier=tier, dep=dep, x=z[:, 0], y=z[:, 1], log=log))

    def tb(i, c): return np.loadtxt(io.BytesIO(zf.read(f"pair{i:04d}.txt")))[:, list(c)]
    T = lambda i, fam, tier, dep, c=(0, 1), log=False: (lambda z: add(f"pr{i}", fam, tier, dep, z[:, 0], z[:, 1], log))(tb(i, c))
    T(19, "geyser", 2, "T")
    for i in (43, 44, 45, 46): T(i, "ncep", 1, "S")
    T(48, "hipel", 1, "T", (1, 0)); T(69, "mooijT", 1, "T", (1, 0))
    for i in (65, 66, 67): T(i, "stocks", 1, "T")
    z = tb(76, (0, 1)); n = len(z); h = n // 2 + 1; order = [k for i in range(h) for k in (i, i + 174) if k < n]   # countries interleaved
    z = z[np.array(order)]; add("pr76", "fao", 2, "C", z[:, 0], z[:, 1])
    T(78, "nep", 2, "T"); T(79, "nep", 2, "T", (1, 0)); T(80, "nep", 2, "T", (1, 0))
    T(84, "county", 2, "S", (1, 0)); T(89, "soilbio", 1, "I", (1, 0)); T(90, "soilbio", 1, "I", (1, 0)); T(92, "soilbio", 2, "I", (1, 0)); T(93, "mopex", 2, "S", log=True)
    T(104, "balltrack", 2, "I")
    c = pd.read_csv(os.path.join(D, "lt_interventions_standard_v1", "uniform_reference.csv"))
    for i, Z in ((1, 507.), (2, 512.)): add(f"chamber{i}", "chamber", 1, "I", c[f"pol_{i}"], (c[f"angle_{i}"] - Z) * 720 / 1023)
    e = rd("engel.csv"); add("engel", "engel", 2, "I", e.income, e.foodexp, True)
    b = rd("BudgetUK.csv"); add("budUK", "budgets", 2, "I", b.income, b.totexp, True)
    notes.append("budIT: income is a class code and totexp in an undocumented unit; not analysed")
    d = rd("Davis.csv"); add("davis", "davis", 1, "I", d.weight, d.repwt)
    s = rd("ilri.sheep.csv").sort_values(["year", "ram"], kind="stable"); add("sheep", "sheep", 1, "C", s.birthwt, s.weanwt)
    w = rd("birthwt.csv"); add("birthwt", "birthwt", 2, "I", w.lwt * 0.45359237, w.bwt / 1000, True)
    h = rd("PearsonLee.csv"); rng = np.random.default_rng(20261125)
    for g in ("fs", "fd", "ms", "md"):
        t = h[h.gp == g]; k = np.repeat(np.arange(len(t)), np.rint(t.frequency.values * 4).astype(int)); k = rng.permutation(k)[::4]
        add("height_" + g, "heights", 1, "C", t.parent.values[k], t.child.values[k])
    f = rd("nycflights.csv").dropna(subset=["dep_delay", "arr_delay"]).sort_values(["month", "day"], kind="stable")
    add("flightsAll", "flights(not counted)", 1, "C", f.dep_delay, f.arr_delay)
    f1 = f.sample(frac=1, random_state=20261125).drop_duplicates(["month", "day"]).sort_values(["month", "day"]); add("flights", "flights", 1, "I", f1.dep_delay, f1.arr_delay)
    for nm, fl in (("M", "student-mat.csv"), ("P", "student-por.csv")):
        g = pd.read_csv(os.path.join(D, "uci", "student", fl), sep=";").sort_values("school", kind="stable")
        add(f"grade{nm}12", "grades", 1, "C", g.G1, g.G2); add(f"grade{nm}23", "grades", 1, "C", g.G2, g.G3)
    a = pd.read_csv(os.path.join(D, "uci", "actg.csv")); add("cd4", "actg", 1, "I", a.cd40, a.cd420); add("cd8", "actg", 1, "I", a.cd80, a.cd820)
    p = rd("cps_mixtape.csv"); add("cps1", "cps", 1, "I", p.re74, p.re75); add("cps2", "cps", 1, "I", p.re75, p.re78)
    p = rd("PSID7682.csv"); q = p.pivot(index="id", columns="year", values="wage"); add("psid", "psid", 1, "I", q[1976], q[1982], True)
    m = rd("bechdel.csv"); m = m[(pd.to_numeric(m.domgross_2013, errors="coerce") > 0) & (m.budget_2013 > 0)]; add("movies", "movies", 2, "I", m.budget_2013, pd.to_numeric(m.domgross_2013), True)
    e = pd.read_csv(os.path.join(D, "uci", "energy", "energydata_complete.csv"))
    for i, v in enumerate(("T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9"), 1): add(f"energy{i}", "energy", 1, "T", e.T6, e[v])
    for st, nm in (("CO_Boulder_14_W", "Boulder"), ("NE_Lincoln_8_ENE", "Lincoln"), ("GA_Newton_8_W", "Newton")):
        L = [l.split() for y in range(2012, 2020) for l in open(os.path.join(D, "uscrn", f"{st}-{y}.txt"))]
        g = lambda c: np.array([float(r[c]) for r in L])
        air, s5, s50 = g(8), g(23), g(26)
        ok = (air > -90) & (s5 > -90); add(f"soil_{nm}_air5", "soil", 1, "T", air[ok], s5[ok])
        ok = (s50 > -90) & (s5 > -90); add(f"soil_{nm}_5_50", "soil", 1, "T", s5[ok], s50[ok])

    def flow(s):
        t = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, "usgs", s + ".rdb")) if l.startswith("USGS")]
        return pd.Series({r[2]: pd.to_numeric(r[3], errors="coerce") for r in t}, dtype=float)
    for nm, u, v in (("Potomac", "01638500", "01646500"), ("Delaware", "01434000", "01463500"), ("Susquehanna", "01540500", "01570500"), ("Mississippi", "05331000", "05378500"), ("Colorado", "09380000", "09402500"), ("RioGrande", "08313000", "08330000")):
        z = pd.concat([flow(u), flow(v)], axis=1, keys="uv").dropna().sort_index(); add("river_" + nm, "rivers", 1, "T", z.u, z.v, True)
    w = pd.read_csv(os.path.join(D, "fred", "wti.csv"), parse_dates=[0], na_values="."); g = pd.read_csv(os.path.join(D, "fred", "gas.csv"), parse_dates=[0], na_values=".")
    w.columns = ["d", "v"]; g.columns = ["d", "v"]; w["d"] = w.d + pd.Timedelta(days=3)       # Friday week end -> following Monday
    z = g.merge(w, on="d", suffixes=("g", "w")).sort_values("d"); add("fuel", "fuel", 2, "T", np.diff(z.vw) / 42, np.diff(z.vg))
    return out, notes


def main(D, OUTF):
    zf = tuebingen_zip(D)
    META = [l.split() for l in open(os.path.join(D, "tuebingen", "pairmeta.txt")) if l.strip()]
    META = {int(r[0]): ([int(v) for v in r[1:5]], float(r[5])) for r in META}
    P, notes = same_unit_pairs(D, zf)
    R = [dict(id=p["id"], fam=p["fam"], dep=p["dep"], x=p["x"], y=p["y"], src="old", meta=META[int(p["id"][2:])][1] if p["id"].startswith("pr") else np.nan) for p in P]
    done = {p["id"] for p in P}
    # further scalar Tuebingen pairs: dependence class and source family
    I = [*range(5, 18), 18, 22, 23, 24, *range(33, 42), 86, 88, 91, 97, 98, 100, 101, 102, 103, 106]; C = [*range(25, 33), 70, 73, 85, 99, 107]; TT = [42, 47, 49, 50, 51, 68, 72, 77, 81, 82, 83, 87, 94, 95, 96, 108]; S = [1, 2, 3, 4, 20, 21, *range(56, 65), 74, 75]
    dep = {**{i: "I" for i in I}, **{i: "C" for i in C}, **{i: "T" for i in TT}, **{i: "S" for i in S}}
    F = dict(dwd=[1, 2, 3, 4, 20, 21], abalone=range(5, 12), census=[12, 17], autompg=range(13, 17), gag=[18], arrhythmia=[22, 23, 24], concrete=range(25, 33), liver=range(33, 38), pima=range(38, 42), furtwangen=[42, 77], traffic=[47], bafu=[49, 50, 51],
             undata=[*range(56, 65), 73, 74, 75], http=[68], faces=[70], sunspots=[72], fluxnet=[81, 82, 83], milk=[85], rent=[86], snow=[87], bone=[88], soilbio=[91], turkey=[94, 95, 96], balltrack=[97, 98, 102, 103], nlschools=[99], cpus=[100], screen=[101], loco=[106], gabor=[107], stirling=[108])
    fam = {i: k for k, v in F.items() for i in v}
    excl = []
    for i in range(1, 109):
        if f"pr{i}" in done: continue
        (a, b, c, d), w = META[i]
        if a != b or c != d: excl.append(i); continue
        txt = zf.read(f"pair{i:04d}.txt").decode("latin-1")
        rows = []
        for l in txt.splitlines():
            q = l.replace(",", " ").split()
            if not q: continue
            try: rows.append([float(v) for v in q])
            except ValueError: notes.append(f"pr{i}: unreadable line {l[:40]!r}")
        k = {len(r) for r in rows}
        if len(k) > 1: notes.append(f"pr{i}: row lengths {sorted(k)}")
        m = max(k, key=lambda v: sum(len(r) == v for r in rows)); z = np.array([r for r in rows if len(r) == m]); n0 = len(z)
        if i in (81, 82, 83) and m >= 3: z = z[z[:, 2] == 1]
        z = z[:, [a - 1, c - 1]]; z = z[np.isfinite(z).all(1)]
        if len(z) != n0: notes.append(f"pr{i}: {n0} rows read, {len(z)} kept")
        R.append(dict(id=f"pr{i}", fam=fam[i], dep=dep[i], x=z[:, 0], y=z[:, 1], src="new", meta=w))
    notes.append("excluded (multivariate): " + ", ".join(f"pr{i}" for i in excl))
    np.savez(OUTF, info=json.dumps([{k: v for k, v in r.items() if k not in "xy"} for r in R]), **{f"x{i}": r["x"] for i, r in enumerate(R)}, **{f"y{i}": r["y"] for i, r in enumerate(R)})
    print(len(R), "pairs loaded, counted", sum(r["id"] != "flightsAll" for r in R), "families", len({r["fam"] for r in R if r["id"] != "flightsAll"})); print("\n".join(notes))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
