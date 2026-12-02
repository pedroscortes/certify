"""Figure 1 (introduction): coverage of the two-step report and widths of the effect range, d = 2, equal variances.

The range is the one of Section 5 as simulated in Section 8: inverse-Wishart numerator whose prior scale is fixed by the first
three rows (certsim.range3.t4_scale_free, d = 2 branch, vectorised here), computed on the centred (Helmert) rows, so an
unknown mean costs one row. The two-step report uses the same n - 1 centred rows. Writes figures/fig_effect.pdf and prints
the numbers quoted in the text with their Monte Carlo standard errors (figures/fig_effect_numbers.txt).

Run: OMP_NUM_THREADS=1 nice -n 15 python3 make_fig_effect.py
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
from certsim.range3 import wishart, N0                     # noqa: E402  scatter matrices (Bartlett), n0 = 3 rows
from certsim.range import effect_range, diameter, covers   # noqa: E402  closed-form range, d = 2
from certsim.comparators import learn_then_wald            # noqa: E402  two-step report

ALPHA = 0.05
rng = np.random.default_rng(np.random.SeedSequence(20261126, spawn_key=(99,)))
from style import apply_style, SERIES, INK, MUTED  # noqa: E402
apply_style()


def model(b):
    return np.array([[1.0, 0.0], [b, 1.0]])            # X = A e, e ~ N(0, I): X_1 = e_1, X_2 = b X_1 + e_2


def draw(n, b, R):
    """Centred data: n - 1 Helmert rows; scatter of the first N0 rows and of the rest."""
    neff = n - 1
    A = model(b)
    W1 = wishart(rng, N0, A, R)
    W2 = wishart(rng, neff - N0, A, R)
    return neff, W1, W2


def range_sf(neff, W1, W2):
    nr = neff - N0
    g = np.trace(W1, axis1=1, axis2=2) / (N0 * 2)
    S = W2 / (nr * g)[:, None, None]
    return effect_range(nr, S[:, 0, 0], S[:, 0, 1], S[:, 1, 1], alpha=ALPHA, psi0=1.0, nu=3.0)


def two_step(neff, W1, W2):
    S = (W1 + W2) / neff
    return learn_then_wald(neff, S[:, 0, 0], S[:, 0, 1], S[:, 1, 1])


lines = []
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.4), constrained_layout=True)
x = np.linspace(0.02, 2.4, 60)
R_cov = 40_000
sty = [dict(color=SERIES[0], ls="-", marker=None), dict(color=SERIES[1], ls="--", marker=None), dict(color=SERIES[2], ls="-.", marker=None)]
for n, s in zip((100, 10_000, 1_000_000), sty):
    cov = []
    for t in x:
        b = t * n ** -0.25
        neff, W1, W2 = draw(n, b, R_cov)
        lo, hi, z = two_step(neff, W1, W2)
        cov.append(covers(b, lo, hi, z).mean())
    cov = np.array(cov)
    ax[0].plot(x, cov, lw=1.5, color=s["color"], ls=s["ls"], label=f"$n=10^{int(np.log10(n))}$")
    se = np.sqrt(cov * (1 - cov) / R_cov).max()
    lines.append(f"two-step coverage n={n}: at b n^(1/4) = 0.1, 0.5, 1, 2: "
                 + ", ".join(f"{np.interp(v, x, cov):.3f}" for v in (.1, .5, 1, 2))
                 + f"; min {cov.min():.3f} at {x[cov.argmin()]:.2f}; max s.e. {se:.4f}; R = {R_cov} per point")
ax[0].axhline(1 - ALPHA, color=MUTED, lw=0.8, ls=":")
ax[0].text(0.05, 0.958, "nominal 0.95", color=MUTED, fontsize=7.5)
ax[0].set_ylim(0.4, 1.0)
ax[0].set_xlabel(r"effect size, $b\,n^{1/4}$")
ax[0].set_ylabel("coverage")
ax[0].legend(frameon=False, loc="lower right")

ns = np.array([1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8])
R_w = 4000
worst, worst_se, wald, wald_se, cover_min = [], [], [], [], []
for n in ns:
    n = int(n)
    best = (-1, 0, 0)
    wl = []
    cmin = 1.0
    for t in np.geomspace(0.15, 8, 40):
        b = t * n ** -0.25
        neff, W1, W2 = draw(n, b, R_w)
        lo, hi, z = range_sf(neff, W1, W2)
        dd = diameter(lo, hi, z)
        cmin = min(cmin, covers(b, lo, hi, z).mean())
        if dd.mean() > best[0]:
            best = (dd.mean(), dd.std(ddof=1) / np.sqrt(R_w), t)
        l2, h2, z2 = two_step(neff, W1, W2)
        wl.append(np.nanmean(h2 - l2))
    worst.append(best[0]); worst_se.append(best[1]); wald.append(np.mean(wl)); cover_min.append(cmin)
    lines.append(f"n={n:.0e}: range worst mean diameter {best[0]:.4f} (s.e. {best[1]:.5f}) at b n^(1/4) = {best[2]:.2f}; "
                 f"lower bound {0.5 * (1 - 2 * ALPHA) ** 1.5 * n ** -0.25:.4f}; ratio {best[0] / (0.5 * (1 - 2 * ALPHA) ** 1.5 * n ** -0.25):.2f}; "
                 f"mean Wald length {np.mean(wl):.5f}; min coverage of the range over the grid {cmin:.4f}")
worst = np.array(worst)
lb = 0.5 * (1 - 2 * ALPHA) ** 1.5 * ns ** -0.25
sl = np.polyfit(np.log(ns[-3:]), np.log(worst[-3:]), 1)[0]
lines.append(f"log-log slope of the worst mean diameter over n = 1e6..1e8: {sl:.3f}")
ax[1].loglog(ns, worst, color=SERIES[0], ls="-", marker="o", ms=3.5, lw=1.5, label="anytime range (worst case)")
ax[1].loglog(ns, lb, color=INK, ls=":", lw=1.3, label=r"lower bound, $\propto n^{-1/4}$")
ax[1].loglog(ns, wald, color=SERIES[1], ls="--", marker="s", ms=3, lw=1.5, label=r"two-step Wald, $\propto n^{-1/2}$")
ax[1].set_xlabel("$n$")
ax[1].set_ylabel("width")
ax[1].legend(frameon=False, loc="lower left", fontsize=7.5)
for a, t in zip(ax, "ab"):
    a.set_title(f"({t})", loc="left")
fig.savefig(os.path.join(HERE, "figures", "fig_effect.pdf"))
with open(os.path.join(HERE, "figures", "fig_effect_numbers.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
