# Two-stage construction with a strip |x'-x|<=w in place of blocks: the points kept have intensity mu=sqrt(2/w)
# in the (x,x') plane; the value is the length per unit of the longest increasing chain in the strip.
import numpy as np,bisect,sys
rng=np.random.default_rng(3); T=40000.
def lis(x,X):
    o=np.argsort(x); t=[]
    for v in X[o]:
        i=bisect.bisect_left(t,v)
        if i==len(t): t.append(v)
        else: t[i]=v
    return len(t)
for w in (.8,1.,1.2,1.4,1.7,2.,2.5,3.,4.):
    mu=(2/w)**.5; r=[]
    for _ in range(4):
        N=rng.poisson(mu*2*w*T); x=rng.random(N)*T; r.append(lis(x,x+rng.uniform(-w,w,N))/T)
    print("strip w %.2f mu %.3f  value %.4f +- %.4f"%(w,mu,np.mean(r),np.std(r,ddof=1)/2),flush=True)
