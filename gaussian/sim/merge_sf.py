"""Merge out/v2/EXP blocks into out/v2_EXP.csv and print a summary (also written to out/v2_summary.txt).
  python3 merge_sf.py [EXP ...]"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import run_sf as V
from certsim import certificate as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
lines = []


def blocks(exp, ci):
    fs = sorted(glob.glob(os.path.join(OUT, "v2", exp, f"c{ci:03d}_b*.npz")))
    if not fs:
        return None, 0.0
    z = [np.load(f) for f in fs]
    return np.concatenate([x["raw"] for x in z]), float(sum(x["cpu"] for x in z))


def se_p(p, R):
    return (p * (1 - p) / R) ** .5


def m_time():
    rows = []
    for ci, c in enumerate(V.cells_loc_time()):
        o, cpu = blocks("loc_time", ci)
        if o is None or len(o) < c["R"]:
            continue
        t = o[:, :2].max(1); tau = np.where(t == 0, c["cap"], t).astype(float); R = len(o)
        K = float(C.K_forward(c["b"])); se = tau.std(ddof=1) / R ** .5
        rows.append(dict(b=c["b"], R=R, mean=tau.mean(), se=se, KET=K * tau.mean(), KET_se=K * se, median=np.median(tau),
                         wrong=(o[:, 1] > 0).mean(), capped=int((t == 0).sum()), g_mean=o[:, 2].mean(), cpu=cpu))
    return pd.DataFrame(rows)


def m_level():
    rows = []
    for ci, c in enumerate(V.cells_loc_level()):
        o, cpu = blocks("loc_level", ci)
        if o is None or len(o) < c["R"]:
            continue
        jk, kj = o[:, 0] > 0, o[:, 1] > 0; R = len(o); a = c["a"]
        false = (jk | kj) if a == 0 else jk
        d = dict(a=a, R=R, nmax=c["cap"], false=false.mean(), false_se=se_p(false.mean(), R), cpu=cpu)
        if a > 0:
            t = np.where(kj, o[:, 1], c["cap"]).astype(float)
            d.update(mean_right_cens=t.mean(), mean_right_cens_se=t.std(ddof=1) / R ** .5, no_right=(~kj).mean())
        if a == 0.2:
            for n in (100, 1000, 10_000, 20_000):
                d[f"false_by_{n}"] = (jk & (o[:, 0] <= n)).mean()
                d[f"right_by_{n}"] = (kj & (o[:, 1] <= n)).mean()
        rows.append(d)
    return pd.DataFrame(rows)


def m_off():
    rows = []
    for ci, c in enumerate(V.cells_loc_off()):
        o, cpu = blocks("loc_off", ci)
        if o is None or len(o) < c["R"]:
            continue
        R = len(o)
        for n in (200, 1000, 5000):
            f, g = (o[:, 0] > 0) & (o[:, 0] <= n), (o[:, 1] > 0) & (o[:, 1] <= n)
            rows.append(dict(b=c["b"], r=c["r"], n=n, R=R, right=(f & ~g).mean(), wrong=(g & ~f).mean(), both=(f & g).mean(),
                             exactly_one=(f ^ g).mean(), undecided=(~f & ~g).mean()))
    return pd.DataFrame(rows)


def m_range():
    rows = []
    for ci, c in enumerate(V.cells_range_split()):
        o, cpu = blocks("range_split", ci)
        if o is None:
            continue
        R = len(o); fwd = c["truth"] == "forward"
        d = dict(n=c["n"], h=c["h"], truth=c["truth"], R=R)
        for k, lab in ((0, "sf"), (5, "oracle")):
            diam, cov, emp, f, g = (o[:, k + i] for i in range(5))
            right, wrong = (f, g) if fwd else (g, f)
            if c["h"] == 0:
                right, wrong = np.zeros(R), np.maximum(f, g)
            d.update({f"{lab}_diam": diam.mean(), f"{lab}_diam_se": diam.std(ddof=1) / R ** .5, f"{lab}_miss": 1 - cov.mean(),
                      f"{lab}_empty": emp.mean(), f"{lab}_right": (right * (1 - wrong)).mean(), f"{lab}_wrong": (wrong * (1 - right)).mean()})
        r = o[:, 0] / np.where(o[:, 5] > 0, o[:, 5], np.nan)
        d["ratio_of_means"] = o[:, 0].mean() / o[:, 5].mean()
        dd = o[:, 0] - o[:, 5]
        d["ratio_se"] = dd.std(ddof=1) / R ** .5 / o[:, 5].mean()   # se of the paired difference, relative to the oracle mean
        rows.append(d)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    exps = sys.argv[1:] or ["loc_time", "loc_level", "loc_off", "range_split"]
    fn = dict(loc_time=m_time, loc_level=m_level, loc_off=m_off, range_split=m_range)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 400)
    for e in exps:
        df = fn[e]()
        df.to_csv(os.path.join(OUT, f"v2_{e}.csv"), index=False, float_format="%.6g")
        print(f"== {e}\n{df.to_string(index=False)}\n", flush=True)
