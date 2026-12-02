"""Cost of the full design in core-hours from the pilot blocks (cpu seconds per unit of work, per experiment), split into
laptop and lab-server parts (cells above design.SERVER_THRESHOLD_H go to the server).
Work per replicate: design 'work' (steps of a path kernel; 1 for a fixed-n draw; n^2 for the rank certificate), rescaled for
pilot cells run with a shorter horizon (nmax_pilot: linear for path kernels, quadratic for the rank kernel).
  python3 cost.py  ->  out/design/cost.csv and a printed summary"""
import csv, glob, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from certsim import design as DZ

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", "design")
rows = []; tot = dict(laptop=0.0, server=0.0)
for name, E in DZ.DESIGN.items():
    cpu = work = 0.0
    for ci, c in enumerate(E["cells"]):
        fs = glob.glob(os.path.join(D, "pilot", name, f"c{ci:03d}_b*.npz"))
        if not fs:
            continue
        p = 2 if E["kernel"] == "rank" else 1
        scale = (c["nmax_pilot"] / c["nmax"]) ** p if "nmax_pilot" in c else 1.0
        for f in fs:
            z = np.load(f); cpu += float(z["cpu"]); work += int(z["R"]) * c["work"] * scale
    rate = cpu / work if work else math.nan
    for ci, c in enumerate(E["cells"]):
        h = c["R"] * c["work"] * rate / 3600
        m = "server" if (E.get("machine") == "server" or h > DZ.SERVER_THRESHOLD_H) else "laptop"
        tot[m] += h if h == h else 0.0
        rows.append(dict(experiment=name, cell=ci, R=c["R"], work=c["work"], core_hours=h, machine=m))
    print(f"{name:12s} pilot cpu {cpu:8.1f} s, rate {rate:.3g} s per unit work, full {sum(r['core_hours'] for r in rows if r['experiment'] == name):8.3f} core-hours")
tot["laptop"] += DZ.OLD["core_hours"]
with open(os.path.join(D, "cost.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"laptop (incl. {DZ.OLD['core_hours']} for run.py --full): {tot['laptop']:.1f} core-hours; lab server: {tot['server']:.1f} core-hours")
