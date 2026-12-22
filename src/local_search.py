"""Local search for large chains among points with offsets at most 2.
Usage: python local_search.py L seed runs steps"""
import numpy as np,sys
def search(x,y,X,Y,key,rng,steps):
    o=np.argsort(key); x,y,X,Y=x[o],y[o],X[o],Y[o]; N=len(x)
    C=(np.subtract.outer(x,x)*np.subtract.outer(X,X)<0)|(np.subtract.outer(y,y)*np.subtract.outer(Y,Y)<0)
    ins=np.zeros(N,bool); cnt=np.zeros(N,int)
    for i in range(N):
        if cnt[i]==0: ins[i]=True; cnt+=C[i]
    g=cur=best=int(ins.sum()); keep=ins.copy(); tabu=np.zeros(N,int)
    for it in range(1,steps+1):
        free=np.flatnonzero(~ins&(cnt==0))
        if len(free): v=rng.choice(free)
        else:
            one=np.flatnonzero(~ins&(cnt==1)&(tabu<it))
            v=rng.choice(np.flatnonzero(~ins&(cnt<=2))) if len(one)==0 or rng.random()<.002 else rng.choice(one)
        out=np.flatnonzero(ins&C[v])
        for w in out: ins[w]=False; cnt-=C[w]; tabu[w]=it+7+rng.integers(10)
        ins[v]=True; cnt+=C[v]; cur+=1-len(out)
        if cur>best: best=cur; keep=ins.copy()
    assert not C[np.ix_(keep,keep)].any() and keep.sum()==best
    return g,best,o[keep]
if __name__=="__main__":
    L=float(sys.argv[1]); rng=np.random.default_rng(int(sys.argv[2])); D=2.; R=[]
    for _ in range(int(sys.argv[3])):
        N=rng.poisson(4*D*D*L); x=rng.random(N)*L; y=rng.random(N)*L; a=rng.uniform(-D,D,N); b=rng.uniform(-D,D,N)
        k=(x+a>0)&(x+a<L)&(y+b>0)&(y+b<L); x,y,a,b=x[k],y[k],a[k],b[k]
        g,m,_k=search(x,y,x+a,y+b,abs(a)+abs(b),rng,int(sys.argv[4])); R.append((g/L,m/L))
    print("L",L,"greedy %.3f  local search %.3f"%tuple(np.mean(R,0)))
