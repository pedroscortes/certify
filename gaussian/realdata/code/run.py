import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ratio_lib import *; from load import pairs; import pandas as pd
RES=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"results"); RS=(1.,1.25,1.5,2.)
def row(p,x,y,scale):
    n=x.size; bl=1 if p["dep"]=="I" else math.ceil(math.sqrt(n)); main="st" if p["dep"]=="I" else "bl"; m=200 if n>=201 else 100
    o=analyse(x,y,m,bl); o100=analyse(x,y,100,bl)
    r=dict(id=p["id"],family=p["fam"],tier=p["tier"],dep=p["dep"],scale=scale,m=m,block=bl)
    r.update({k:o[k] for k in ("n","sdj","sdk","qp","R2","A","B","need_fwd","kurt_j","kurt_k")})
    for t in ("ex","st",main): r.update({f"{t}_lowA":o[t+"_A"],f"{t}_lowB":o[t+"_B"]})
    r["main_lowA"],r["main_lowB"],r["main_lowqp"],r["main_lowpq"],r["gate"]=o[main+"_A"],o[main+"_B"],o[main+"_qp"],o[main+"_pq"],o[main+"_gate"]
    r["m100_lowA"],r["m100_lowB"]=o100[main+"_A"],o100[main+"_B"]
    r["block_sd_inflation_A"]=o["bl_sA"]/o["st_sA"]
    for q in RS:
        r[f"O_{q}"]=decide(o,main,q); r[f"D_{q}"]=decide(o,main,q,"D"); r[f"Oex_{q}"]=decide(o,"ex",q); r[f"Oiid_{q}"]=decide(o,"st",q); r[f"O100_{q}"]=decide(o100,main,q); r[f"Dex_{q}"]=decide(o,"ex",q,"D")
    r["V"]="AGREE" if o["qp"]>1 else "DISAGREE"
    r["PM"]="AGREE" if r["main_lowqp"]>1 else ("DISAGREE" if r["main_lowpq"]>1 else "ABSTAIN")
    lo,hi=(r["main_lowB"],r["main_lowA"]); r["supported_r"]=f"{'j->k' if hi>lo else 'k->j'} on [{max(min(lo,hi),0):.2f},{max(lo,hi):.2f})" if max(lo,hi)>1 else "none above 1"
    return r
P,notes=pairs(); R=[row(p,p["x"],p["y"],"raw") for p in P]
for p in P:
    if p["log"] and (p["x"]>0).all() and (p["y"]>0).all(): R.append(row(p,np.log(p["x"]),np.log(p["y"]),"log"))
    elif p["log"]: notes.append(f"{p['id']}: log scale skipped, nonpositive values")
T=pd.DataFrame(R); T.to_csv(os.path.join(RES,"pairs.csv"),index=False,float_format="%.5g")
open(os.path.join(RES,"load_notes.txt"),"w").write("\n".join(notes)+"\n")
S=T[(T.scale=="raw")&(T.id!="flightsAll")].copy(); S["w"]=1/S.groupby("family").id.transform("size")
rows=[]
def count(name,ser,w,sub):
    c={k:(int((ser==k).sum()),round(float(w[ser==k].sum()),2)) for k in ("AGREE","DISAGREE","NEITHER","ABSTAIN")}
    d=c["AGREE"][1]+c["DISAGREE"][1]
    rows.append(dict(subset=sub,rule=name,**{k:v[0] for k,v in c.items()},**{k+"_w":v[1] for k,v in c.items()},acc_pairs=round(c["AGREE"][0]/max(1,c["AGREE"][0]+c["DISAGREE"][0]),3),acc_weighted=round(c["AGREE"][1]/d,3) if d else np.nan))
for sub,s in (("all",S),("tier1",S[S.tier==1]),("tier2",S[S.tier==2]),("indep",S[S.dep=="I"]),("dependent",S[S.dep!="I"])):
    for nm in [f"{k}_{q}" for k in ("O","D","O100","Oiid","Oex","Dex") for q in RS]+["V","PM"]: count(nm,s[nm],s.w,sub)
pd.DataFrame(rows).to_csv(os.path.join(RES,"summary.csv"),index=False)
pd.set_option("display.width",250,"display.max_columns",60,"display.max_rows",300)
print(len(S),S.family.nunique()); print("\n".join(notes))
print(T[["id","scale","dep","tier","n","sdj","sdk","qp","R2","A","B","need_fwd","kurt_j","kurt_k","main_lowA","main_lowB","O_1.0","O_1.25","O_1.5","O_2.0","D_1.0","D_2.0","V","PM","gate"]].to_string(float_format=lambda v:f"{v:.3g}"))
q=pd.DataFrame(rows); print(q[q.rule.isin([f"{k}_{r}" for k in("O","D","Oex") for r in RS]+["V","PM"])].to_string())
