"""Shared matplotlib style for the paper figures: serif text, thin marks, recessive axes; identity carried by colour AND by
line style and marker, so that every figure reads in greyscale."""
import matplotlib.pyplot as plt

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4", "#6250d6"]   # categorical slots in fixed order
LS = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
MK = ["o", "s", "^", "D", "v"]
INK = "#0b0b0b"
MUTED = "#52514e"
GRID = "#d9d8d4"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
        "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "axes.labelcolor": INK, "text.color": INK,
        "lines.linewidth": 1.5, "lines.markersize": 4, "pdf.fonttype": 42, "savefig.dpi": 300,
    })


def series(k):
    return dict(color=SERIES[k], ls=LS[k], marker=MK[k])
