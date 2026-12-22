"""Greedy rule in order of |a|+|b|, offsets with |a|+|b|<=S, on [0,L]^4. Accepted counts / L with s<=1,2,2.5,3,4 : mean and standard error."""
import numpy as np
def one(L,S,rng):
    N=rng.poisson(4*S*S*L); x=rng.random(N)*L; y=rng.random(N)*L; a=rng.uniform(-S,S,N); b=rng.uniform(-S,S,N); s=abs(a)+abs(b); X=x+a; Y=y+b
    k=(s<=S)&(X>0)&(X<L)&(Y>0)&(Y<L); o=np.argsort(s[k]); P=np.stack([x[k][o],X[k][o],y[k][o],Y[k][o]]); s=s[k][o]
    A=np.empty((4,int(4*L)+50)); n=0; t=[]
    for i in range(len(s)):
        p=P[:,i]; q=A[:,:n]
        if not (((q[0]<p[0])!=(q[1]<p[1]))|((q[2]<p[2])!=(q[3]<p[3]))).any(): A[:,n]=p; n+=1; t.append(s[i])
    t=np.array(t); return [(t<=u).sum()/L for u in (1,2,2.5,3,4)]
for L,reps,seed in ((100,200,5),(400,120,77)):
    rng=np.random.default_rng(seed)
    R=np.array([one(L,4.,rng) for _ in range(reps)])
    print("L",L,"runs",reps,"mean",R.mean(0).round(4),"standard error",(R.std(0,ddof=1)/reps**.5).round(4),flush=True)
