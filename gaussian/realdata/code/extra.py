import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ratio_lib import *; from load import pairs,D; import pandas as pd
RES=os.path.join(os.path.dirname(D),"results"); T=pd.read_csv(os.path.join(RES,"pairs.csv")); S=T[(T.scale=="raw")&(T.id!="flightsAll")].copy(); S["w"]=1/S.groupby("family").id.transform("size")
print("V equals O on committed pairs:")
for q in ("1.0","1.25","1.5","2.0"):
    for k in ("O","Oex","D"):
        c=S[S[f"{k}_{q}"].isin(["AGREE","DISAGREE"])]; print(" ",k,q,len(c),"committed; V differs on",int((c.V!=c[f"{k}_{q}"]).sum()),"; V accuracy there",round((c.V=="AGREE").mean(),3),"; V accuracy on the rest",round((S.drop(c.index).V=="AGREE").mean(),3))
for q in ("1.25","1.5","2.0"):
    for k in ("D","O"): print(k,q,"AGREE:",list(S[S[f"{k}_{q}"]=="AGREE"].id)," DISAGREE:",list(S[S[f"{k}_{q}"]=="DISAGREE"].id) if k=="D" else "")
print("beliefs (point estimates): one-sided B<=r:",{r:(int((S.B<=r).sum()),round(float(S.w[S.B<=r].sum()),1)) for r in (1,1.25,1.5,2,5,10)},"two-sided |log B|<=log r:",{r:(int((np.abs(np.log(S.B))<=math.log(r)).sum()),round(float(S.w[np.abs(np.log(S.B))<=math.log(r)].sum()),1)) for r in (1.25,1.5,2,5,10)}, "of",len(S),S.family.nunique())
print("accepted direction excluded (main lower B > r):",{r:int((S.main_lowB>r).sum()) for r in (1,1.25,1.5,2)}," reverse excluded (lower A > r):",{r:int((S.main_lowA>r).sum()) for r in (1,1.25,1.5,2)})
print("exact bound excludes but blocked/studentised does not (A,r=1):",list(S[(S.ex_lowA>1)&(S.main_lowA<=1)].id)," (B):",list(S[(S.ex_lowB>1)&(S.main_lowB<=1)].id))
print("median block inflation of sd, dependent pairs:",round(S[S.dep!="I"].block_sd_inflation_A.median(),2),"max",round(S[S.dep!="I"].block_sd_inflation_A.max(),2))
L=T[T.scale=="log"]; print("log scale O:",{q:L[f"O_{q}"].value_counts().to_dict() for q in ("1.0","1.25","1.5","2.0")},"V",L.V.value_counts().to_dict())
print("basis groups, V and O at 1.5:")
G={"same quantity at two times (time order)":["pr43","pr44","pr45","pr46","pr89","pr90","sheep","height_fs","height_fd","height_ms","height_md","gradeM12","gradeM23","gradeP12","gradeP23","cd4","cd8","cps1","cps2","psid"],
"attenuating or passive media":[i for i in S.id if i.startswith(("energy","soil"))]+["pr48","pr69"],"transport downstream":[i for i in S.id if i.startswith("river")],}
for g,l in G.items(): s=S[S.id.isin(l)]; print(" ",g,len(s),"V",s.V.value_counts().to_dict(),"O1.5",s["O_1.5"].value_counts().to_dict(),"D1.5",s["D_1.5"].value_counts().to_dict())
# 4. units
P={p["id"]:p for p in pairs()[0]}
def show(nm,x,y,m):
    o=analyse(x,y,m); t="supports "+{k:v for k,v in (("AGREE","j->k"),("DISAGREE","k->j"),("NEITHER","neither"),("ABSTAIN","undecided"))}[decide(o,"st",1.25)]
    print(f"  {nm:34s} A={o['A']:.4g} B={o['B']:.4g} lowA(st)={o['st_A']:.4g} lowA(exact)={o['ex_A']:.4g} lowB(st)={o['st_B']:.4g} at r=1.25: {t}")
print("UNITS"); u=[]
p=P["birthwt"]; lb=0.45359237
for nm,a,b in (("mother kg, child kg",1,1),("mother lb, child g",1/lb,1000),("mother kg, child 100 g (hg)",1,10),("mother kg, child oz",1,1000/28.349523)): show("birthwt "+nm,p["x"]*a,p["y"]*b,100)
p=P["flights"]
for nm,a,b in (("dep min, arr min",1,1),("dep h, arr min",1/60,1),("dep min, arr h",1,1/60)): show("flights "+nm,p["x"]*a,p["y"]*b,200)
p=P["pr104"]
show("pr104 time, time",p["x"],p["y"],100); show("pr104 1/time, 1/time",1/p["x"],1/p["y"],100)
p=P["cd4"]
for nm,a,b in (("cells, cells",1,1),("k in units of 2 cells",1,.5)): show("cd4 "+nm,p["x"]*a,p["y"]*b,200)
p=P["fuel"]; show("fuel USD/gal, USD/gal",p["x"],p["y"],200); show("fuel USD/barrel, USD/gal",p["x"]*42,p["y"],200); show("fuel USD/gal, cent/l",p["x"],p["y"]*100/3.785,200)
# post hoc: arms and monitoring of cd4, cd8
print("POST HOC cd4, cd8 by arm, and log, sqrt")
a=pd.read_csv(os.path.join(D,"uci","actg.csv"))
for c in (("cd40","cd420"),("cd80","cd820")):
    for arm in (0,1,2,3): s=a[a.trt==arm]; show(f"{c[0]} arm {arm} n={len(s)}",s[c[0]].values,s[c[1]].values,200)
    s=a[(a[c[0]]>0)&(a[c[1]]>0)]; show(c[0]+" log",np.log(s[c[0]]).values,np.log(s[c[1]]).values,200); show(c[0]+" sqrt",np.sqrt(s[c[0]]).values,np.sqrt(s[c[1]]).values,200)
print("monitoring cd4, 50 random orders, studentised start 200, checkpoints every 5: first n at which k->j is excluded at r")
rng=np.random.default_rng(1); x,y=P["cd4"]["x"],P["cd4"]["y"]; F={r:[] for r in (1.,1.25,1.5,2.)}; W=0
for _ in range(50):
    i=rng.permutation(x.size); hit={}; w=False
    for n in range(200,x.size+1,5):
        o=analyse(x[i[:n]],y[i[:n]],200)
        for r in F:
            if r not in hit and o["st_A"]>r: hit[r]=n
        w|=o["st_B"]>1
    W+=w
    for r in F: F[r].append(hit.get(r,np.inf))
print({r:(float(np.median(v)),int(np.isfinite(v).sum())) for r,v in F.items()},"orders with lower(B)>1 at some time:",W,"of 50")
