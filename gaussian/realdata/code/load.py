"""Loaders. Every pair: (id, family, tier, dep, x=accepted cause, y=accepted effect). Dependent classes keep/sort row order for blocking."""
import os, numpy as np, pandas as pd
D=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),"downloads")
def rd(f,**k): return pd.read_csv(os.path.join(D,"rd",f),**k)
def pairs():
    out=[]; notes=[]
    def add(id,fam,tier,dep,x,y,log=False):
        z=np.c_[np.asarray(x,float),np.asarray(y,float)]; z=z[np.isfinite(z).all(1)]
        u=[np.unique(z[:,i]).size for i in (0,1)]
        if len(z)<101 or min(u)<15: notes.append(f"{id}: fails Q3 (n={len(z)}, distinct={u})"); return
        out.append(dict(id=id,fam=fam,tier=tier,dep=dep,x=z[:,0],y=z[:,1],log=log))
    def tb(i,c): return np.loadtxt(os.path.join(D,"tuebingen","dat",f"pair{i:04d}.txt"))[:,list(c)]
    T=lambda i,fam,tier,dep,c=(0,1),log=False:(lambda z:add(f"pr{i}",fam,tier,dep,z[:,0],z[:,1],log))(tb(i,c))
    T(19,"geyser",2,"T")
    for i in (43,44,45,46): T(i,"ncep",1,"S")
    T(48,"hipel",1,"T",(1,0)); T(69,"mooijT",1,"T",(1,0))
    for i in (65,66,67): T(i,"stocks",1,"T")
    z=tb(76,(0,1)); n=len(z); h=n//2+1; order=[k for i in range(h) for k in (i,i+174) if k<n]   # countries interleaved (one row missing, alignment approximate)
    z=z[np.array(order)]; add("pr76","fao",2,"C",z[:,0],z[:,1])
    T(78,"nep",2,"T"); T(79,"nep",2,"T",(1,0)); T(80,"nep",2,"T",(1,0))
    T(84,"county",2,"S",(1,0)); T(89,"soilbio",1,"I",(1,0)); T(90,"soilbio",1,"I",(1,0)); T(92,"soilbio",2,"I",(1,0)); T(93,"mopex",2,"S",log=True)
    T(104,"balltrack",2,"I")
    c=pd.read_csv(os.path.join(D,"chamber","x","uniform_reference.csv"))
    for i,Z in ((1,507.),(2,512.)): add(f"chamber{i}","chamber",1,"I",c[f"pol_{i}"],(c[f"angle_{i}"]-Z)*720/1023)
    e=rd("engel.csv"); add("engel","engel",2,"I",e.income,e.foodexp,True)
    b=rd("BudgetUK.csv"); add("budUK","budgets",2,"I",b.income,b.totexp,True)
    notes.append("budIT: fails Q2 on opening the file (income is a class code 1 to 19, totexp in another undocumented unit); not analysed")
    d=rd("Davis.csv"); add("davis","davis",1,"I",d.weight,d.repwt)
    s=rd("ilri.sheep.csv").sort_values(["year","ram"],kind="stable"); add("sheep","sheep",1,"C",s.birthwt,s.weanwt)
    w=rd("birthwt.csv"); add("birthwt","birthwt",2,"I",w.lwt*0.45359237,w.bwt/1000,True)
    h=rd("PearsonLee.csv"); rng=np.random.default_rng(20261125)
    for g in ("fs","fd","ms","md"):
        t=h[h.gp==g]; k=np.repeat(np.arange(len(t)),np.rint(t.frequency.values*4).astype(int)); k=rng.permutation(k)[::4]
        add("height_"+g,"heights",1,"C",t.parent.values[k],t.child.values[k])
    f=rd("nycflights.csv").dropna(subset=["dep_delay","arr_delay"]).sort_values(["month","day"],kind="stable")
    add("flightsAll","flights(not counted)",1,"C",f.dep_delay,f.arr_delay)
    f1=f.sample(frac=1,random_state=20261125).drop_duplicates(["month","day"]).sort_values(["month","day"]); add("flights","flights",1,"I",f1.dep_delay,f1.arr_delay)
    for nm,fl in (("M","student-mat.csv"),("P","student-por.csv")):
        g=pd.read_csv(os.path.join(D,"uci","student",fl),sep=";").sort_values("school",kind="stable")
        add(f"grade{nm}12","grades",1,"C",g.G1,g.G2); add(f"grade{nm}23","grades",1,"C",g.G2,g.G3)
    a=pd.read_csv(os.path.join(D,"uci","actg.csv")); add("cd4","actg",1,"I",a.cd40,a.cd420); add("cd8","actg",1,"I",a.cd80,a.cd820)
    p=rd("cps_mixtape.csv"); add("cps1","cps",1,"I",p.re74,p.re75); add("cps2","cps",1,"I",p.re75,p.re78)
    p=rd("PSID7682.csv"); q=p.pivot(index="id",columns="year",values="wage"); add("psid","psid",1,"I",q[1976],q[1982],True)
    m=rd("bechdel.csv"); m=m[(pd.to_numeric(m.domgross_2013,errors="coerce")>0)&(m.budget_2013>0)]; add("movies","movies",2,"I",m.budget_2013,pd.to_numeric(m.domgross_2013),True)
    e=pd.read_csv(os.path.join(D,"uci","energy","energydata_complete.csv"))
    for i,v in enumerate(("T1","T2","T3","T4","T5","T7","T8","T9"),1): add(f"energy{i}","energy",1,"T",e.T6,e[v])
    for st,nm in (("CO_Boulder_14_W","Boulder"),("NE_Lincoln_8_ENE","Lincoln"),("GA_Newton_8_W","Newton")):
        L=[l.split() for y in range(2012,2020) for l in open(os.path.join(D,"uscrn",f"{st}-{y}.txt"))]
        g=lambda c:np.array([float(r[c]) for r in L])
        # fields (1-based) 8 = T_DAILY_MEAN? readme: 8 T_DAILY_MEAN, 9 T_DAILY_AVG, 24 soil 5 cm, 27 soil 50 cm
        air,s5,s50=g(8),g(23),g(26)
        ok=(air>-90)&(s5>-90); add(f"soil_{nm}_air5","soil",1,"T",air[ok],s5[ok])
        ok=(s50>-90)&(s5>-90); add(f"soil_{nm}_5_50","soil",1,"T",s5[ok],s50[ok])
    def flow(s):
        t=[l.rstrip("\n").split("\t") for l in open(os.path.join(D,"usgs",s+".rdb")) if l.startswith("USGS")]
        return pd.Series({r[2]:pd.to_numeric(r[3],errors="coerce") for r in t},dtype=float)
    for nm,u,v in (("Potomac","01638500","01646500"),("Delaware","01434000","01463500"),("Susquehanna","01540500","01570500"),("Mississippi","05331000","05378500"),("Colorado","09380000","09402500"),("RioGrande","08313000","08330000")):
        z=pd.concat([flow(u),flow(v)],axis=1,keys="uv").dropna().sort_index(); add("river_"+nm,"rivers",1,"T",z.u,z.v,True)
    w=pd.read_csv(os.path.join(D,"fred","wti.csv"),parse_dates=[0],na_values="."); g=pd.read_csv(os.path.join(D,"fred","gas.csv"),parse_dates=[0],na_values=".")
    w.columns=["d","v"]; g.columns=["d","v"]; w["d"]=w.d+pd.Timedelta(days=3)       # Friday week end -> following Monday
    z=g.merge(w,on="d",suffixes=("g","w")).sort_values("d"); add("fuel","fuel",2,"T",np.diff(z.vw)/42,np.diff(z.vg))
    return out,notes
