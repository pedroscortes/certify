"""Applies one deliberate error at a time (direction or scale exchanged) to a copy of the package and checks that the
test suite fails. Run: nice -n 15 python3 tests/mutation_check.py"""
import os, shutil, subprocess, sys, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = [  # file, original, mutated, description
 ("certificate.py", "lx = math.log1p(-eta) + 0.5 * n * t * a * a * (skk - sjj)", "lx = math.log1p(-eta) + 0.5 * n * t * a * a * (sjj - skk)", "drift sign in log x"),
 ("certificate.py", "sp = skk + c * (skk - sjj)", "sp = skk + c * (sjj - skk)", "drift sign in the profile"),
 ("certificate.py", "t = 2.0 / Q", "t = 1.0 / Q", "scale of the rival"),
 ("certificate.py", "n * (pjj * skk + pkk * sjj", "n * (pjj * sjj + pkk * skk", "prior entries exchanged"),
 ("certificate.py", "+ 0.5 * nu * math.log(dP)", "+ nu * math.log(dP)", "prior scale power"),
 ("certificate.py", "r = decide(n, skk, sjk, sjj, lm, eta, INF)", "r = decide(n, sjj, sjk, skk, lm, eta, INF)", "kj bracket not exchanged"),
 ("certificate.py", "r = decide(n, s22, s12, s11, lm, eta, thr, 200, 0.0, w2)", "r = decide(n, s11, s12, s22, lm, eta, thr, 200, 0.0, w2)", "kj path not exchanged"),
 ("certificate.py", "out[r, 0] = a\n        out[r, 1] = b", "out[r, 0] = b\n        out[r, 1] = a", "outputs exchanged"),
 ("certificate.py", "r = decide(n, kk, jk, jj, lm, self.eta, self.thr)", "r = decide(n, jj, jk, kk, lm, self.eta, self.thr)", "class kj not exchanged"),
 ("certificate.py", "if not (skk > 0 and sjj > 0):", "logm = logm + 3.0\n    if not (skk > 0 and sjj > 0):", "evidence inflated by 3"),
 ("certificate.py", "np.log1p(b**4 / (2 * (1 + b**2)))", "np.log1p(b**4 / (1 + b**2))", "K factor 2"),
 ("range.py", "(s22 + D / s22) < q", "(s11 + D / s11) < q", "zero tested with the wrong direction"),
 ("range.py", "h2 = (q - s11 - D / s11) / s11", "h2 = (q - s11 - D / s11) / s22", "width scaled by the wrong variance"),
 ("range.py", "bh = s12 / s11", "bh = s12 / s22", "regression in the wrong direction"),
 ("range.py", "n * psi0 * (s11 + s22)", "n * (s11 + s22)", "prior scale"),
 ("comparators.py", "inside0 | (2 * n * np.log(qr / qm) <= c1)", "inside0 | (2 * n * np.log(qf / qm) <= c1)", "SD zero with the wrong direction"),
 ("comparators.py", "qm * np.exp(c2 / (2 * n))", "qm * np.exp(c2 / n)", "SD threshold scale"),
 ("comparators.py", "fwd = s11 < s22\n    b, a", "fwd = s11 > s22\n    b, a", "MLE direction"),
 ("comparators.py", "fwd = s11 < s22\n    bh", "fwd = s11 > s22\n    bh", "Wald direction"),
 ("comparators.py", "math.log(1 / alpha) / k)", "2 * math.log(1 / alpha) / k)", "split UI threshold scale"),
 ("comparators.py", "(s11 + s22 - s12 * s12 / s22) / (s11 + s22 - s12 * s12 / s11)", "(s11 + s22 - s12 * s12 / s11) / (s11 + s22 - s12 * s12 / s22)", "LR sign"),
]
bad = 0
for f, o, m, d in M:
    tmp = tempfile.mkdtemp()
    for sub in ("certsim", "tests"):
        shutil.copytree(os.path.join(ROOT, sub), os.path.join(tmp, sub), ignore=shutil.ignore_patterns("__pycache__"))
    p = os.path.join(tmp, "certsim", f); s = open(p).read()
    assert s.count(o) >= 1, (f, o)
    open(p, "w").write(s.replace(o, m))
    t = "tests/test_certificate.py" if f == "certificate.py" else "tests/test_range_comparators.py"
    r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", t], cwd=tmp, capture_output=True, text=True)
    hit = [x for x in r.stdout.splitlines() if x.startswith("FAILED") or x.startswith("ERROR")]
    print("caught " if r.returncode == 1 else "MISSED ", d, "|", hit[0].split(" - ")[0] if hit else "", flush=True)
    bad += r.returncode != 1
    shutil.rmtree(tmp)
print("missed:", bad, "of", len(M))
