"""Figure of the variance-ratio report of analysis B (lt_spice_v1), from the result file only.

Reads   ../results/analysis_b.json   (code/analysis_b.py; primary permutation, the sample sizes fixed in the protocol)
Writes  ../../figures/fig_app_ratio.pdf
For each experiment it draws, at each sample size of the protocol grid, the split of the r axis by Algorithm 2: "neither fits"
below min(rho_R, rho_F), "only forward" between rho_F and rho_R when rho_F < rho_R, "both fit" above max(rho_R, rho_F), with the
declared bound r0 marked. Nothing is computed from data.
Run: python3 -I -B application/code/make_fig_app.py   (from gaussian/reproduce; numpy and matplotlib)
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.abspath(os.path.join(HERE, "..", ".."))
os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
sys.path.insert(0, PAPER)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from style import GRID, INK, MUTED, SERIES, apply_style  # noqa: E402

with open(os.path.join(HERE, "..", "results", "analysis_b.json")) as f:
    ab = json.load(f)

apply_style()
fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.6), constrained_layout=True, sharey=True)
for ax, (e, title) in zip(axes, [("1", "(a) experiment I"), ("2", "(b) experiment II")]):
    p = ab["exp"][e]["primary"]
    r0 = p["r0"]
    g = p["grid"]
    n = [x["n"] for x in g]
    rr = [x["rho_R"] for x in g]
    rf = [x["rho_F"] for x in g]
    if not all(x["gate_open"] for x in g):
        sys.exit("make_fig_app.py: gate closed at a grid point; the shading below assumes it open")
    lo = [max(1.0, min(a, b)) for a, b in zip(rr, rf)]
    hi = [max(a, b) for a, b in zip(rr, rf)]
    top = 3e4
    ax.fill_between(n, 1.0, lo, color=GRID, alpha=0.9, lw=0, label="neither fits")
    ax.fill_between(n, lo, hi, where=[b < a for a, b in zip(rr, rf)], color=SERIES[0], alpha=0.25, lw=0, label="only forward")
    # rho_F is drawn clipped at r = 1, the bottom of the axis, so that the line and the grey fill agree between grid points;
    # markers only where rho_F >= 1 (rho_F = 0.53 at n = 10 in experiment II)
    ax.plot(n, [max(1.0, x) for x in rf], color=SERIES[0], marker="o", ms=3, lw=1.1,
            markevery=[i for i, x in enumerate(rf) if x >= 1.0])
    ax.plot(n, rr, color=SERIES[1], marker="s", ms=3, lw=1.1, ls="--")
    ax.axhline(r0, color=INK, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1.0, top)
    ax.set_xlim(n[0] * 0.8, n[-1] * 1.25)
    ax.set_xlabel("$n$")
    ax.set_title(title, loc="left")
axes[0].set_ylabel("declared bound $r$")
handles = [Patch(color=GRID, alpha=0.9, lw=0, label="neither fits"),
           Patch(color=SERIES[0], alpha=0.25, lw=0, label="only forward"),
           Line2D([], [], color=SERIES[0], marker="o", ms=3, lw=1.1, label=r"$\rho_F$"),
           Line2D([], [], color=SERIES[1], marker="s", ms=3, lw=1.1, ls="--", label=r"$\rho_R$"),
           Line2D([], [], color=INK, lw=0.8, ls=":", label="declared bound $r_0$")]
fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=6.5, handlelength=1.8, columnspacing=1.4)
out = os.path.join(PAPER, "figures", "fig_app_ratio.pdf")
fig.savefig(out)
print("wrote", out)
print("I: rho_F", [round(x["rho_F"], 3) for x in ab["exp"]["1"]["primary"]["grid"]])
print("II: rho_F", [round(x["rho_F"], 3) for x in ab["exp"]["2"]["primary"]["grid"]])
print("II: rho_R", [round(x["rho_R"], 1) for x in ab["exp"]["2"]["primary"]["grid"]])
