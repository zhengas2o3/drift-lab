
"""Core statistics for drift-lab. Pure standard library."""
from __future__ import annotations
import math
from collections import Counter

def _check(xs, name):
    xs=[float(x) for x in xs]
    if not xs: raise ValueError(f"{name} must not be empty")
    if any(not math.isfinite(x) for x in xs): raise ValueError(f"{name} contains non-finite values")
    return xs

def mean(xs): return sum(xs)/len(xs)
def variance(xs, sample=False):
    m=mean(xs); d=len(xs)-1 if sample else len(xs)
    if d<=0: return 0.0
    return sum((x-m)**2 for x in xs)/d
def quantile(sorted_xs, q):
    if not 0<=q<=1: raise ValueError("q must be in [0,1]")
    if len(sorted_xs)==1: return sorted_xs[0]
    pos=q*(len(sorted_xs)-1); lo=int(math.floor(pos)); hi=min(lo+1,len(sorted_xs)-1)
    return sorted_xs[lo]+(sorted_xs[hi]-sorted_xs[lo])*(pos-lo)
def summary(xs):
    xs=_check(xs,"values"); s=sorted(xs)
    return {"n":len(xs),"mean":mean(xs),"std":math.sqrt(variance(xs)),
            "min":s[0],"p25":quantile(s,0.25),"median":quantile(s,0.5),
            "p75":quantile(s,0.75),"max":s[-1]}

def ks_statistic(a,b):
    """Two-sample Kolmogorov-Smirnov D statistic."""
    a=sorted(_check(a,"reference")); b=sorted(_check(b,"current"))
    i=j=0; d=0.0
    # walk merged distinct values
    vals=sorted(set(a+b))
    ia=ib=0
    for v in vals:
        while ia<len(a) and a[ia]<=v: ia+=1
        while ib<len(b) and b[ib]<=v: ib+=1
        d=max(d,abs(ia/len(a)-ib/len(b)))
    return d

def ks_pvalue(d,n,m):
    """Asymptotic KS p-value (Marsaglia-Tsang-Wang style series)."""
    if d<=0: return 1.0
    ne=n*m/(n+m)
    lam=(math.sqrt(ne)+0.12+0.11/math.sqrt(ne))*d
    if lam<0.4: return 1.0
    total=0.0
    for k in range(1,101):
        term=2*((-1)**(k-1))*math.exp(-2*(k*lam)**2)
        total+=term
        if abs(term)<1e-12: break
    return min(1.0,max(0.0,total))

def _bin_edges(ref,bins):
    s=sorted(ref); edges=[]
    for i in range(1,bins):
        e=quantile(s,i/bins)
        if not edges or e>edges[-1]: edges.append(e)
    return edges
def _proportions(xs,edges):
    counts=[0]*(len(edges)+1)
    for x in xs:
        idx=0
        while idx<len(edges) and x>edges[idx]: idx+=1
        counts[idx]+=1
    return [c/len(xs) for c in counts]
def psi_from_proportions(expected,actual,eps=1e-4):
    if len(expected)!=len(actual): raise ValueError("proportion vectors differ in length")
    total=0.0
    for e,a in zip(expected,actual):
        e=max(e,eps); a=max(a,eps)
        total+=(a-e)*math.log(a/e)
    return total
def psi_numeric(ref,cur,bins=10):
    ref=_check(ref,"reference"); cur=_check(cur,"current")
    if bins<2: raise ValueError("bins must be >= 2")
    edges=_bin_edges(ref,bins)
    return psi_from_proportions(_proportions(ref,edges),_proportions(cur,edges))
def psi_label(psi):
    if psi<0.1: return "stable"
    if psi<0.25: return "moderate shift"
    return "significant shift"

def _hist_proportions(ref,cur,bins):
    lo=min(min(ref),min(cur)); hi=max(max(ref),max(cur))
    if lo==hi: return [1.0],[1.0]
    width=(hi-lo)/bins
    def props(xs):
        c=[0]*bins
        for x in xs:
            idx=int((x-lo)/width); idx=min(idx,bins-1); c[idx]+=1
        return [v/len(xs) for v in c]
    return props(ref),props(cur)
def _kl(p,q):
    return sum(pi*math.log(pi/qi) for pi,qi in zip(p,q) if pi>0)
def js_from_proportions(p,q):
    if len(p)!=len(q): raise ValueError("proportion vectors differ in length")
    m=[(pi+qi)/2 for pi,qi in zip(p,q)]
    return 0.5*_kl(p,m)+0.5*_kl(q,m)  # nats, max ln2
def jensen_shannon(ref,cur,bins=20):
    ref=_check(ref,"reference"); cur=_check(cur,"current")
    p,q=_hist_proportions(ref,cur,bins)
    return js_from_proportions(p,q)

def wasserstein1(a,b):
    """Exact empirical 1-Wasserstein distance via CDF integral."""
    a=sorted(_check(a,"reference")); b=sorted(_check(b,"current"))
    vals=sorted(set(a+b)); ia=ib=0; total=0.0
    for idx,v in enumerate(vals[:-1]):
        while ia<len(a) and a[ia]<=v: ia+=1
        while ib<len(b) and b[ib]<=v: ib+=1
        total+=abs(ia/len(a)-ib/len(b))*(vals[idx+1]-v)
    return total

def compare_numeric(ref,cur,bins=10):
    ref=_check(ref,"reference"); cur=_check(cur,"current")
    sr,sc=summary(ref),summary(cur)
    pooled=math.sqrt((variance(ref)+variance(cur))/2)
    smd=(sc["mean"]-sr["mean"])/pooled if pooled>0 else 0.0
    d=ks_statistic(ref,cur); psi=psi_numeric(ref,cur,bins=bins)
    return {"reference":sr,"current":sc,"mean_shift":sc["mean"]-sr["mean"],
            "standardized_mean_difference":smd,
            "variance_ratio":(variance(cur)/variance(ref)) if variance(ref)>0 else float("inf"),
            "ks_statistic":d,"ks_pvalue":ks_pvalue(d,len(ref),len(cur)),
            "psi":psi,"psi_label":psi_label(psi),
            "jensen_shannon":jensen_shannon(ref,cur),
            "wasserstein1":wasserstein1(ref,cur)}

def compare_categorical(ref,cur):
    ref=[str(x) for x in ref]; cur=[str(x) for x in cur]
    if not ref or not cur: raise ValueError("inputs must not be empty")
    cats=sorted(set(ref)|set(cur)); cr,cc=Counter(ref),Counter(cur)
    p=[cr.get(c,0)/len(ref) for c in cats]; q=[cc.get(c,0)/len(cur) for c in cats]
    psi=psi_from_proportions(p,q)
    # chi-square homogeneity statistic
    chi=0.0
    for c in cats:
        total_c=cr.get(c,0)+cc.get(c,0); grand=len(ref)+len(cur)
        for obs,n in ((cr.get(c,0),len(ref)),(cc.get(c,0),len(cur))):
            exp=total_c*n/grand
            if exp>0: chi+=(obs-exp)**2/exp
    return {"categories":cats,
            "reference_proportions":dict(zip(cats,p)),
            "current_proportions":dict(zip(cats,q)),
            "total_variation":0.5*sum(abs(pi-qi) for pi,qi in zip(p,q)),
            "psi":psi,"psi_label":psi_label(psi),
            "jensen_shannon":js_from_proportions(p,q),
            "chi_square":chi,"degrees_of_freedom":max(len(cats)-1,0),
            "new_categories":sorted(set(cur)-set(ref)),
            "missing_categories":sorted(set(ref)-set(cur))}
def total_variation(p,q):
    return 0.5*sum(abs(pi-qi) for pi,qi in zip(p,q))
