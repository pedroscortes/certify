"""Timing of the certificate: one exact sweep at n, and the certificate monitored at every n from 10 on an independent
Gaussian pair, for the covered, implemented and hybrid priors; each configuration in a fresh subprocess (memory = growth of
the maximum resident set after compilation).
  python timing.py run [DIR]      (appends to DIR/timing.jsonl; DIR defaults to out)
  python timing.py table [DIR]    (DIR/timing.json, DIR/tables/timing.tex)
  python timing.py one CFG        (one configuration, JSON, e.g. '{"mode": "exact", "n": 1000, "prior": "hybrid"}')"""
import json, math, os, resource, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
OUTD = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] != "one" else "out"
OUT = os.path.join(OUTD, "timing.jsonl")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def worker(cfg):
    from certify import ranks as RK, certificate as T
    N, mode, pn = cfg["n"], cfg["mode"], cfg["prior"]
    P = T.PRIORS[pn](N)
    rng = np.random.default_rng(5)
    xj, xk = rng.normal(size=N), rng.normal(size=N)
    g = np.random.default_rng(6); lab, xi, ze, eta = g.uniform(size=(4, N))
    rk = np.empty(N, np.int64); rk[np.lexsort((lab, xk))] = np.arange(N)
    U50 = RK.seq_u(rk[:50], xi[:50])                                   # compile outside the timed region
    T.exact_infG(xj[:50], U50, xk[:50], eta, ze, 50, False, *P.args())
    T.certifyG(xj[:50], xk[:50], np.argsort(np.argsort(xk[:50])), xi, eta, ze, 1.0, math.log(40), 10, False, *P.args())
    base = rss_mb()
    if mode == "exact":
        U = RK.seq_u(rk, xi); t0 = time.perf_counter()
        v = T.exact_infG(xj, U, xk, eta, ze, N, False, *P.args())
        r = dict(exact_sweep=time.perf_counter() - t0, log_inf=float(v[0]))
    else:
        t0 = time.perf_counter()
        tc, nex = T.certifyG(xj, xk, rk, xi, eta, ze, 1.0, math.log(40), 10, False, *P.args())
        tot = time.perf_counter() - t0
        r = dict(total=tot, per_update=tot / N, searches=int(nex), certified_at=int(tc))
    r.update(mem_mb=rss_mb() - base, rss_base_mb=base, RES=P.RES, n_components=int(P.cg.size), D=int(P.D), cfg=cfg,
             load1=os.getloadavg()[0])
    return r


def run():
    os.makedirs(OUTD, exist_ok=True); cfgs = []
    for n in (1000, 2000, 5000, 10000, 20000):
        for p in ("covered", "implemented", "hybrid"):
            cfgs.append(dict(mode="exact", n=n, prior=p))
    for n in (1000, 10000, 20000):
        for p in ("covered", "implemented", "hybrid"):
            cfgs.append(dict(mode="stream", n=n, prior=p))
    for c in cfgs:
        for rep in range(2 if c["n"] <= 5000 else 1):
            p = subprocess.run([sys.executable, __file__, "one", json.dumps(c)], capture_output=True, text=True, timeout=3600)
            line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else json.dumps(dict(error=p.stderr[-500:], cfg=c))
            open(OUT, "a").write(line + "\n"); print(line, flush=True)


def table():
    rs = [json.loads(l) for l in open(OUT) if "error" not in l]
    best = {}
    for r in rs:
        k = (r["cfg"]["mode"], r["cfg"]["n"], r["cfg"]["prior"]); v = r.get("exact_sweep", r.get("total"))
        if k not in best or v < best[k].get("exact_sweep", best[k].get("total")):
            best[k] = r
    out = {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in sorted(best.items())}
    json.dump(out, open(os.path.join(OUTD, "timing.json"), "w"), indent=1)

    def f(x):
        return f"{x * 1e3:.0f} ms" if x < 1 else f"{x:.1f} s"
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{One exact sweep} & \multicolumn{3}{c}{Every $n$ to $n$, null data} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"$n$ & covered & implemented & hybrid & covered & implemented & hybrid \\", r"\midrule"]
    for n in (1000, 2000, 5000, 10000, 20000):
        e = [best.get(("exact", n, p)) for p in ("covered", "implemented", "hybrid")]
        s = [best.get(("stream", n, p)) for p in ("covered", "implemented", "hybrid")]
        L.append(f"{n} & " + " & ".join(f(x["exact_sweep"]) if x else "" for x in e) + " & " + " & ".join(f(x["total"]) if x else "" for x in s) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.join(OUTD, "tables"), exist_ok=True)
    open(os.path.join(OUTD, "tables", "timing.tex"), "w").write("\n".join(L) + "\n")
    ex = sorted((n, r["exact_sweep"]) for (m, n, p), r in best.items() if m == "exact" and p == "covered" and n >= 2000)
    if len(ex) > 1:
        x = np.log([a for a, _ in ex]); y = np.log([b for _, b in ex]); out["slope_covered_exact_2000_20000"] = float(np.polyfit(x, y, 1)[0])
        json.dump(out, open(os.path.join(OUTD, "timing.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "one":
        print(json.dumps(worker(json.loads(sys.argv[2]))))
    elif sys.argv[1] == "run":
        run()
    else:
        table()
