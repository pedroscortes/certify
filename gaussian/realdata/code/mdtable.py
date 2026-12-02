import pandas as pd,os
d=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T=pd.read_csv(os.path.join(d,"results","pairs.csv"))
c={"AGREE":"A","DISAGREE":"D","NEITHER":"N","ABSTAIN":"-"}
for sc in ("raw","log"):
    print(f"\n| id ({sc}) | dep, tier | n | q/p | R2 | A | 1/B | low A | low B | O at 1, 1.25, 1.5, 2 | D same | V |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _,r in T[T.scale==sc].iterrows():
        o=" ".join(c[r[f"O_{q}"]] for q in ("1.0","1.25","1.5","2.0")); e=" ".join(c[r[f"D_{q}"]] for q in ("1.0","1.25","1.5","2.0"))
        print(f"| {r.id} | {r.dep}{r.tier} | {r.n} | {r.qp:.3g} | {r.R2:.2f} | {r.A:.3g} | {r.need_fwd:.3g} | {r.main_lowA:.3g} | {r.main_lowB:.3g} | {o} | {e} | {c[r.V]} |")
