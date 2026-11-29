"""Controlled check on the light tunnel of the Causal Chambers: primary run, sensitivities S1 to S5 and assumption checks.
  python chambers.py DATA OUTDIR [hybrid|implemented] [SET:CAUSE:EFFECT ...]
DATA holds lt_interventions_standard_v1/*.csv and lt_test_v1/ir_sensors.csv. Writes OUTDIR/runs.csv and OUTDIR/checks.csv
(runs_sub.csv, checks_sub.csv when pairs are selected)."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import pandas as pd
from scipy import stats
from certify import certificate as RT

PR = "hybrid"; OUT = "out"; only = []
D1 = D3 = None


def set_data(data):
    global D1, D3
    D1 = os.path.join(data, 'lt_interventions_standard_v1'); D3 = os.path.join(data, 'lt_test_v1')

C1_PAIRS = [('red', 'current'), ('green', 'current'), ('blue', 'current'),
            ('red', 'ir_1'), ('red', 'vis_1'), ('green', 'vis_1'), ('blue', 'vis_1'),
            ('red', 'ir_2'), ('red', 'vis_2'),
            ('l_11', 'ir_1'), ('l_11', 'vis_1'),
            ('pol_1', 'angle_1'), ('pol_2', 'angle_2')]
C3_PAIRS = [('red', 'ir_1'), ('red', 'ir_2'), ('red', 'ir_3'), ('red', 'current')]


def c1():
    return pd.read_csv(os.path.join(D1, 'uniform_reference.csv'))


def c2(colour, level):
    return pd.read_csv(os.path.join(D1, f'uniform_{colour}_{level}.csv'))


def c3_blocks():
    df = pd.read_csv(os.path.join(D3, 'ir_sensors.csv'))
    b1 = df[(df.flag == 0) & (df.t_ir_1 == 3) & (df.diode_ir_1 == 2)]
    b2 = df[(df.flag == 1) & (df.t_ir_1 == 3) & (df.diode_ir_1 == 2)]
    return b1.reset_index(drop=True), b2.reset_index(drop=True)


def rows(n, seed, N=5000):
    return np.random.default_rng(20261126 + seed).permutation(n)[:min(n, N)]


# ---------------------------------------------------------------- assumption checks
def ols(x, y):
    X = np.column_stack([np.ones_like(x), x]); b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b, y - X @ b


def lin_test(x, y):
    z = (x - x.mean()) / x.std()
    X1 = np.column_stack([np.ones_like(z), z]); X3 = np.column_stack([X1, z ** 2, z ** 3])
    r1 = y - X1 @ np.linalg.lstsq(X1, y, rcond=None)[0]; r3 = y - X3 @ np.linalg.lstsq(X3, y, rcond=None)[0]
    s1, s3 = r1 @ r1, r3 @ r3; n = y.size
    F = ((s1 - s3) / 2) / (s3 / (n - 4))
    return float(F), float(stats.f.sf(F, 2, n - 4)), float(1 - s3 / s1)   # last: share of residual SS removed


def bp_test(x, e):
    e2 = e ** 2; X = np.column_stack([np.ones_like(x), x])
    f = X @ np.linalg.lstsq(X, e2, rcond=None)[0]
    R2 = 1 - ((e2 - f) ** 2).sum() / ((e2 - e2.mean()) ** 2).sum()
    return float(stats.chi2.sf(e2.size * R2, 1))


def _gram(v):
    d = (v[:, None] - v[None, :]) ** 2
    med = np.median(d[np.triu_indices(v.size, 1)])
    if med <= 0: med = d[d > 0].mean() if np.any(d > 0) else 1.
    K = np.exp(-d / med); H = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    return K, H


def hsic_perm(x, e, B=500, seed=0):
    x = (x - x.mean()) / (x.std() or 1); e = (e - e.mean()) / (e.std() or 1)
    _, Hx = _gram(x); Ky, _ = _gram(e)
    stat = (Hx * Ky).sum()
    g = np.random.default_rng(seed); c = 0
    for _ in range(B):
        p = g.permutation(e.size)
        c += (Hx * Ky[np.ix_(p, p)]).sum() >= stat
    return float((c + 1) / (B + 1))


def acf(e, lag):
    e = e - e.mean(); return float((e[:-lag] * e[lag:]).sum() / (e * e).sum())


def unit(v):
    u = np.unique(v); g = np.diff(u); g = g[g > 1e-9 * (u[-1] - u[0])] if u.size > 1 else g
    return float(g.min()) if g.size else 0.


# ---------------------------------------------------------------- certificate runs
_cache = {}


def cert(x, y, seed, **kw):
    t = time.time(); N = len(x)
    if N not in _cache:
        _cache[N] = RT.PRIORS[PR](N)
    r = RT.both(np.asarray(x, float), np.asarray(y, float), seed, _cache[N], **kw)
    r['sec'] = round(time.time() - t, 1); return r


def order_time(df):
    return np.argsort(df.timestamp.values, kind='stable')


def analyse(setname, df, c, e, reps):
    n = len(df); x_all = df[c].values.astype(float); y_all = df[e].values.astype(float)
    runs = []

    def add(label, idx, seed, **kw):
        r = cert(x_all[idx], y_all[idx], seed, **kw); r.update(set=setname, cause=c, effect=e, run=label, N=len(idx))
        runs.append(r); print(json.dumps(r), flush=True)
    p0 = rows(n, 0)
    add('primary', p0, 0)
    for s in (1, 2, 3, 4): add(f'S1_seed{s}', rows(n, s), s)
    add('S2_time_order', order_time(df)[:min(n, 5000)], 0)
    add('S3_null_response', p0, 0, dequantise='null-response')
    if n > 5000: add('S4_all_rows', rows(n, 0, N=n), 0)
    for lab, d in reps:
        xr, yr = d[c].values.astype(float), d[e].values.astype(float); ir = rows(len(d), 0)
        r = cert(xr[ir], yr[ir], 0); r.update(set=setname, cause=c, effect=e, run=f'S5_{lab}', N=len(ir))
        runs.append(r); print(json.dumps(r), flush=True)
    # checks on the primary rows
    x, y = x_all[p0], y_all[p0]
    b, res = ols(x, y)
    F, pF, share = lin_test(x, y)
    h1 = p0[:1000]
    _, res1 = ols(x_all[h1], y_all[h1])
    ph = hsic_perm(x_all[h1], res1, B=500)
    pbp = bp_test(x, res)
    ot = order_time(df); rt = y_all[ot] - (b[0] + b[1] * x_all[ot])
    rho = stats.spearmanr(df.timestamp.values[ot], rt).correlation
    hy = unit(y_all); sdr = res.std()
    chk = dict(set=setname, cause=c, effect=e, n=n, N=len(p0), slope=b[1], R2=1 - res.var() / y.var(),
               lin_F=F, lin_p=pF, lin_share=share, hsic_p=ph, bp_p=pbp, acf1=acf(rt, 1), acf10=acf(rt, 10), drift_rho=rho,
               h_effect=hy, h_over_sd=hy / sdr if sdr > 0 else np.inf, levels_cause=np.unique(x_all).size,
               levels_effect=np.unique(y_all).size, skew_cause=stats.skew(x), kurt_cause=stats.kurtosis(x),
               skew_res=stats.skew(res), kurt_res=stats.kurtosis(res))
    print(json.dumps({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in chk.items()}), flush=True)
    return runs, chk


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = []
    ref = c1()
    for c, e in C1_PAIRS:
        reps = []
        if c in ('red', 'green', 'blue'):
            reps = [(f'{c}_{lv}', c2(c, lv)) for lv in ('mid', 'strong')]
        jobs.append(('C1', ref, c, e, reps))
    b1, b2 = c3_blocks()
    print('C3 block sizes', len(b1), len(b2), flush=True)
    for c, e in C3_PAIRS:
        jobs.append(('C3', b1, c, e, [('block2', b2)]))
    R, K = [], []
    for s, d, c, e, reps in jobs:
        if only and f'{s}:{c}:{e}' not in only: continue
        r, k = analyse(s, d, c, e, reps); R += r; K.append(k)
        pd.DataFrame(R).to_csv(os.path.join(OUT, 'runs.csv' if not only else 'runs_sub.csv'), index=False)
        pd.DataFrame(K).to_csv(os.path.join(OUT, 'checks.csv' if not only else 'checks_sub.csv'), index=False)


if __name__ == '__main__':
    set_data(sys.argv[1]); OUT = sys.argv[2]
    PR = sys.argv[3] if len(sys.argv) > 3 else "hybrid"
    assert PR in ("hybrid", "implemented")
    only = sys.argv[4:]
    main()
