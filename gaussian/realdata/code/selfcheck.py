import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from ratio_lib import *
print("c_n",[round(math.exp(logc(n)),3) for n in (10,30,100,300,1000,10000,100000)],"(note: 9.59 3.12 1.86 1.45 1.24 1.075 1.024)")
print("a",round(a_of(.05),3),round(a_of(.025),3),"(note: 2.503 2.797)")
rng=np.random.default_rng(7)
# controls at fixed n: reversed EV truth (k->j, a=.5, A=1): claims of j->k at r=1 are wrong; forward EV b=.7: power; independence q/p=2
for nm in ("gauss","t5"):
    d=(lambda s: rng.normal(size=s)) if nm=="gauss" else (lambda s: rng.standard_t(5,s)/math.sqrt(5/3))
    R={}
    for tr in ("rev a=.5","fwd b=.7","indep q/p=2"):
        cnt={}
        for _ in range(1000):
            e1,e2=d(1000),d(1000)
            if tr[0]=="r": y=e1; x=.5*y+e2
            elif tr[0]=="f": x=e1; y=.7*x+e2
            else: x=e1; y=math.sqrt(2)*e2
            o=analyse(x,y,200)
            for t in ("ex","st"): k=(t,decide(o,t,1.)); cnt[k]=cnt.get(k,0)+1
        print(nm,tr,{k:v/1000 for k,v in sorted(cnt.items())})
# block control: AR(1) (rho .8) reversed EV truth
w={"st":0,"bl":0}
for _ in range(400):
    def ar(n=2000,r=.8):
        e=rng.normal(size=n); z=np.empty(n); z[0]=e[0]/math.sqrt(1-r*r)
        for t in range(1,n): z[t]=r*z[t-1]+e[t]
        return z*math.sqrt(1-r*r)
    y=ar(); x=.5*y+ar(); o=analyse(x,y,200,block=45)
    for t in w: w[t]+=o[t+"_A"]>1
print("AR(1) wrong exclusion at final n, iid sd / blocked sd:",{k:v/400 for k,v in w.items()})
