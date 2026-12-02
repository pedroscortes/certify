"""Main-text and supplement versions of the generated tables. Run after make_sim.py and make_realdata.py.

The generated files tables/src/*.tex are not edited. This script writes
  tables/main_monitor.tex, tables/main_report.tex   selected rows for the main text
  tables/supp/<name>.tex                            every table of the supplement, with labels prefixed S:, references to
                                                    tables and algorithms of the supplement as \\ref{S:...}, references to the
                                                    main text as \\mref{...} (static numbers baked into supplement.tex), and
                                                    the fixes listed in FIXES.
tables/src/scaling.tex is a copy of ../sim/out/scaling/table_scaling.tex (written by ../sim/scaling.py); its rows for a
procedure that is not part of this paper are removed here.
It stops with an error if a row, label or phrase it expects is missing, so that a regenerated table is not silently altered.
Run: python3 -I -B make_tables.py   (standard library only)
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "tables", "src")
T = os.path.join(HERE, "tables")
SUPP = os.path.join(T, "supp")
SUPP_TABLES = ["sim_monitor", "sim_anc", "sim_range", "sim_paths", "sim_split", "sim_report", "sim_rangeoff", "scaling", "pairs"]
SUPP_LABELS = {"tab:" + n for n in SUPP_TABLES} | {"alg:range"}
# phrase fixes (old, new, required); a required phrase that is absent stops the script
FIXES = {
    "sim_range": [("\\kappa", "\\zeta", True), ("(SD23)", "(SD23, asymptotic level)", True)],
    "sim_paths": [("\\kappa", "\\zeta", True), ("SD23 is valid at one fixed $n$ only.", "SD23 has asymptotic level at one fixed $n$ only.", True)],
    "sim_split": [("(SD23) and", "(SD23, asymptotic) and", True)],
    "pairs": [("The 62 pairs of the sensitivity audit (Section~\\ref{sec:audit})", "The 62 public pairs of Section~\\ref{sec:pairs}", True)],
    "scaling": [("shared with other jobs.", "shared with other jobs (one-minute load average 9 to 28).", True),
                ("; rank, monitored: mean time per update up to $10^4$ on null data (no exact sweep triggered); rank, one exact sweep: "
                 "cost of an update at which the screen passes", "", True)],
}
DROP_ROWS = {"scaling": ["Rank, "]}


def read(name):
    with open(os.path.join(SRC, name + ".tex")) as f:
        s = f.read()
    return s.split("\n", 1)[1] if s.startswith("%") else s


def fail(msg):
    sys.exit("make_tables.py: " + msg)


def to_supp(name, s):
    for old, new, req in FIXES.get(name, []):
        if old not in s:
            if req:
                fail(f"{name}: phrase not found: {old}")
        s = s.replace(old, new)
    for start in DROP_ROWS.get(name, []):
        n0 = s.count("\n" + start)
        if n0 == 0:
            fail(f"{name}: no row starts with {start}")
        s = "\n".join(r for r in s.split("\n") if not r.startswith(start))

    s = s.replace("\\begin{table}[tbp]", "\\begin{table}[!htbp]").replace("\\centering\\footnotesize", "\\centering\\scriptsize").replace("\\begin{table}[t]", "\\begin{table}[!htbp]")

    def lab(m):
        return "\\label{S:" + m.group(1) + "}"

    def ref(m):
        key = m.group(1)
        if key.startswith("S:"):
            return "\\ref{" + key + "}"
        return ("\\ref{S:" + key + "}") if key in SUPP_LABELS else ("\\mref{" + key + "}")

    s = re.sub(r"\\label\{([^}]*)\}", lab, s)
    s = re.sub(r"\\ref\{([^}]*)\}", ref, s)
    return s


def pick_rows(s, keep, start_marker="\\midrule", end_marker="\\bottomrule"):
    """Keep the body rows whose first cell starts with one of `keep`; a continuation row (starting with ' &') follows its row."""
    i = s.index(start_marker) + len(start_marker)
    j = s.index(end_marker, i)
    rows = s[i:j].strip("\n").split("\n")
    out, take, found = [], False, set()
    for r in rows:
        if r.startswith(" &") or r.startswith("&"):
            if take:
                out.append(r)
            continue
        take = any(r.startswith(k) for k in keep)
        if take:
            found |= {k for k in keep if r.startswith(k)}
            out.append(r)
    missing = set(keep) - found
    if missing:
        fail(f"rows not found: {sorted(missing)}")
    return s[:i] + "\n" + "\n".join(out) + "\n" + s[j:]


os.makedirs(SUPP, exist_ok=True)
for n in SUPP_TABLES:
    with open(os.path.join(SUPP, n + ".tex"), "w") as f:
        f.write(f"% written by make_tables.py from tables/src/{n}.tex; do not edit\n" + to_supp(n, read(n)))

# main text: monitoring, four of the seven rules, named in words (the supplement keeps the labels SD23 and LR)
s = read("sim_monitor")
s = pick_rows(s, ["SD23, $n\\ge10$ ", "SD23, $n\\ge100$ ", "LR 2.71", "LR 5.99, $n\\ge100$"],
              end_marker="\\midrule\n$n_{\\max}$")
for old, new in [("SD23, $n\\ge10$ ", "Fixed-$n$ set, $n\\ge10$ "), ("SD23, $n\\ge100$ ", "Fixed-$n$ set, $n\\ge100$ "),
                 ("LR 2.71, $n\\ge10$ ", "Likelihood ratio, cut 2.71, $n\\ge10$ "),
                 ("LR 5.99, $n\\ge100$ ", "Likelihood ratio, cut 5.99, $n\\ge100$ ")]:
    if old not in s:
        fail(f"sim_monitor row not found: {old}")
    s = s.replace(old, new)
old = "\\begin{tabular}{@{}lrrrrrrrr@{}}"
if old not in s:
    fail("sim_monitor tabular spec not found")
s = s.replace(old, "\\begin{tabular}{@{}L{2.35cm}rrrrrrrr@{}}")   # rule names in words wrap in the first column
s = s.replace("\\label{tab:sim_monitor}", "\\label{tab:main_monitor}")
old = "in each column.}"
if old not in s:
    fail("sim_monitor caption end not found")
s = s.replace(old, "in each column. Four of the seven rules of Supplement Table~\\sref{S:tab:sim_monitor} are shown. The fixed-$n$ set "
              "has asymptotic level at one fixed $n$; that table labels it SD23 and the likelihood-ratio rules LR.}")
with open(os.path.join(T, "main_monitor.tex"), "w") as f:
    f.write("% written by make_tables.py from tables/src/sim_monitor.tex; do not edit\n" + s)

# main text: variance-ratio report, four of the eight truths
s = read("sim_report")
s = pick_rows(s, ["forward $b=0.5$, ratio 1 ", "independent, ratio 2 ", "forward $b=0.3$, ratio 0.81",
                  "forward $b=0.5$, ratio $2/3$"])
s = s.replace("\\label{tab:sim_report}", "\\label{tab:main_report}")
old = "(Proposition~\\ref{S:prop:bounds})"
if old not in s:
    fail("sim_report: reference to the displayed bounds not found")
s = s.replace(old, "(Supplement Proposition~\\sref{S:prop:bounds})")
s = s.replace("Standard errors are at most 0.46 points.}\\label{tab:main_report}",
              "Standard errors are at most 0.46 points. Four of the eight truths of Supplement Table~\\sref{S:tab:sim_report} are "
              "shown.}\\label{tab:main_report}")
if "Four of the eight" not in s:
    fail("sim_report caption end not found")
with open(os.path.join(T, "main_report.tex"), "w") as f:
    f.write("% written by make_tables.py from tables/src/sim_report.tex; do not edit\n" + s)
print("wrote tables/main_monitor.tex, tables/main_report.tex and", len(SUPP_TABLES), "tables in tables/supp/")
