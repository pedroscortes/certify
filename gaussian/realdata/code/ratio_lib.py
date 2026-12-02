"""Variance-ratio bounds at a fixed n, written independently of sim/certsim. One core."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import math, functools
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp
from scipy.optimize import brentq
ALPHA=.05
_u=np.arange(-40.,8.0001,.02); _w=1/(1+_u*_u); _W=np.log(_w/_w.sum()); _H=np.exp(_u)
def logM(x,n):                       # n = degrees of freedom of T, log-Cauchy mixture
    N=n-.5
    return logsumexp(-.5*n*_H-N*(np.logaddexp(x-_H,0.)-np.logaddexp(x,0.))+_W)
@functools.lru_cache(None)
def logc(n,alpha=ALPHA):
    L=math.log(1/alpha)
    if n<2 or logM(600.,n)<L: return math.inf
    return brentq(lambda x:logM(x,n)-L,0.,600.,xtol=1e-10)
def _Psi1(a): P=norm.cdf(a);p=norm.pdf(a); return 1-P+p*(a*P+p)/P
@functools.lru_cache(None)
def a_of(alpha): return brentq(lambda a:_Psi1(a)-alpha,0.,12.)
def ybound(s,alpha=ALPHA):
    a=a_of(alpha); t=a*a/2+norm.logcdf(a)+.5*math.log(s)
    return brentq(lambda y:y*y/2+norm.logcdf(y)-t,a-1e-9,50.)
def sd_infl(phi,block):
    """sd of sqrt(n)*mean: i.i.d. version, or from means of consecutive blocks of length `block`"""
    n=phi.size
    if block<=1: return phi.std()
    k=n//block; m=phi[:k*block].reshape(k,block).mean(1)
    return math.sqrt(block*m.var(ddof=1))
def analyse(x,y,m=200,block=1,alpha=ALPHA):
    """x = accepted cause j, y = accepted effect k. Returns a dict of estimates and bounds (A: exclusion of y->x, B: of x->y)"""
    x=np.asarray(x,float); y=np.asarray(y,float); n=x.size
    x=x-x.mean(); y=y-y.mean(); p=x@x/n; q=y@y/n; c=x@y/n
    ej=x-c/q*y; ek=y-c/p*x; wj=ej@ej/n; wk=ek@ek/n
    A=q/wj; B=p/wk
    o=dict(n=n,sdj=math.sqrt(p),sdk=math.sqrt(q),R2=c*c/(p*q),A=A,B=B,qp=q/p,need_fwd=1/B,
           kurt_j=float((x**4).mean()/p**2),kurt_k=float((y**4).mean()/q**2))
    lc=logc(n-1,alpha)
    for nm,v in (("A",A),("B",B),("iA",1/A),("iB",1/B)): o["ex_"+nm]=v*math.exp(-lc)
    yb=ybound(max(n/m,1.),alpha)
    phA=y*y/q-ej*ej/wj; phB=x*x/p-ek*ek/wk; phQ=y*y/q-x*x/p
    for tag,bl in (("st",1),("bl",block)):
        sA=sd_infl(phA,bl); sB=sd_infl(phB,bl); sQ=sd_infl(phQ,bl); f=yb/math.sqrt(n)
        o[tag+"_sA"]=sA; o[tag+"_sB"]=sB
        o[tag+"_A"]=A*math.exp(-sA*f); o[tag+"_B"]=B*math.exp(-sB*f)
        o[tag+"_iA"]=math.exp(-sA*f)/A; o[tag+"_iB"]=math.exp(-sB*f)/B
        o[tag+"_qp"]=q/p*math.exp(-sQ*f); o[tag+"_pq"]=p/q*math.exp(-sQ*f)
        sg=sd_infl(x*ek,bl); z=abs(c)*math.sqrt(n)/sg if sg>0 else math.inf
        o[tag+"_gate"]=bool(z>ybound(max(n/m,1.),alpha/2)); o[tag+"_z"]=z
    return o
def decide(o,tag,r,rule="O"):
    a,b=o[tag+"_A"],o[tag+"_B"]
    if rule=="D": a=max(a,o[tag+"_iA"]); b=max(b,o[tag+"_iB"])
    g=o[("st" if tag=="ex" else tag)+"_gate"]
    ea,eb=a>r,b>r
    if ea and eb: return "NEITHER"
    if ea: return "AGREE" if g else "ABSTAIN"
    if eb: return "DISAGREE" if g else "ABSTAIN"
    return "ABSTAIN"
