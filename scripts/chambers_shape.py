"""Causal Chambers, added checks: (1) does the drive curvature of the red LED seen on ir_1 also appear on other sensors?
g(red) = per-level mean of ir_1 minus its linear fit; effect ~ red + g(red), in sample and with g estimated on one half of
the rows and tested on the other; (2) cause variance against residual variance for polariser setting -> measured angle.
  python chambers_shape.py DATA"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from scipy import stats
import chambers as C

C.set_data(sys.argv[1])
d = C.c1(); x = d.red.values.astype(float)


def shape(idx):
    lv = np.arange(86); m = np.array([d.ir_1.values[idx][x[idx] == v].mean() for v in lv])
    b = np.polyfit(lv, m, 1); return m - np.polyval(b, lv)


def test(idx, g, y):
    X = np.column_stack([np.ones(idx.size), x[idx], g[x[idx].astype(int)]]); yy = y[idx]
    c, *_ = np.linalg.lstsq(X, yy, rcond=None); r = yy - X @ c; s2 = r @ r / (idx.size - 3)
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2]); return c[2], c[2] / se, 2 * stats.norm.sf(abs(c[2] / se))


allr = np.arange(len(d)); h = np.random.default_rng(7).permutation(len(d)); A, B = h[:5000], h[5000:]
for e in ('vis_1', 'vis_2', 'ir_2'):
    y = d[e].values.astype(float)
    print(e, 'in-sample coef, z, p', np.round(test(allr, shape(allr), y), 4), '| split coef, z, p', np.round(test(B, shape(A), y), 4),
          '| slope ratio to ir_1', round(np.polyfit(x, y, 1)[0] / np.polyfit(x, d.ir_1.values, 1)[0], 4))
out = {}
for i, Z in ((1, 507.), (2, 512.)):
    p = C.rows(len(d), 0); xc = d[f'pol_{i}'].values[p].astype(float); yc = (d[f'angle_{i}'].values[p] - Z) * 720 / 1023
    b, r = C.ols(xc, yc)
    out[f'pol_{i}->angle_{i}'] = dict(var_cause=float(xc.var()), var_resid=float(r.var()), slope=float(b[1]), ratio=float(xc.var() / r.var()))
print(json.dumps(out, indent=1))
