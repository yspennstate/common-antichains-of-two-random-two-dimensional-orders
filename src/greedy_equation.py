"""Greedy rule: numerical solution of the equation for Q_s(z1,z2). Floating point.
Usage: python greedy_equation.py 4,3.5,3.5 4,3.5,5 5,3.4,4 6,3.5,4   (1/step, S, largest difference)
State (a,d,e): z1=(0,a), z2=(d,a+e). w at (i, a+j): offset a+j-i. Half weights on ties."""
import numpy as np,sys
def solve(H,S,D):
    h=1./H; n=int(S*H); m=int(D*H); off=np.arange(-n,n+1)
    Q=np.ones((2*n+1,m+1,m+1)); A=off[:,None,None]; dd=np.arange(m+1)[None,:,None]; ee=np.arange(m+1)[None,None,:]
    pad=n+2*m+2*n+5; allk=np.arange(-pad,pad+1)
    def rate(Q,s):   # s in grid units (may be half integer)
        P=Q[:,0,0]; k=np.abs(allk); g=np.zeros(len(allk)); ok=k<=s+1e-9
        g[ok]=2*np.interp(s-k[ok],off,P); g[np.abs(k-s)<1e-9]*=.5
        C=np.concatenate([[0],np.cumsum(g)]); CC=np.concatenate([[0],np.cumsum(C)])
        G=lambda k:g[np.clip(k+pad,0,2*pad)]
        R=lambda lo,hi:C[np.clip(hi+pad+1,0,2*pad+1)]-C[np.clip(lo+pad,0,2*pad+1)]   # sum g over lo..hi
        # i in 0..d, j in 0..e : offsets a+j-i
        cin=np.zeros(Q.shape)
        T=np.zeros((2*n+1,1,m+1))
        for d in range(m+1):
            T+=R(A-d,A-d+ee); cin[:,d:d+1,:]=T
        cin-=.25*G(A)+.25*G(A+ee-dd)
        out=cin*Q
        smax=int(np.floor(s+1e-9))
        def at(da,dd_,de):  # Q at (a+da,d+dd_,e+de), zero outside in d,e
            Z=np.zeros(Q.shape); la,ha=max(0,-da),2*n+1-max(0,da)
            if dd_<=m and de<=m: Z[la:ha,:m+1-dd_,:m+1-de]=Q[la+da:ha+da,dd_:,de:]
            return Z
        for t in range(1,min(m,smax+n)+1):
            # i=-t, j in 0..e (j=0 half): offset a+t+j ; z1 x lowered
            out+=(R(A+t,A+t+ee)-.5*G(A+t))*at(t,t,0)
            # i=d+t, j in 0..e (j=e half): offset a+j-d-t
            out+=(R(A-dd-t,A-dd-t+ee)-.5*G(A-dd-t+ee))*at(0,t,0)
            # j=-t, i in 0..d (i=0 half): offset a-t-i
            out+=(R(A-t-dd,A-t+0*dd)-.5*G(A-t))*at(-t,0,t)
            # j=e+t, i in 0..d (i=d half): offset a+e+t-i
            out+=(R(A+ee+t-dd,A+ee+t+0*dd)-.5*G(A+ee+t-dd))*at(0,0,t)
        for t in range(1,min(m,smax+n)+1):
            for u in range(1,min(m,smax+n-t)+1):
                # i=-t,j=e+u : offset a+t+e+u ; and i=d+t, j=-u : offset a-u-d-t
                out+=G(A+t+ee+u)*at(t,t,u)
                out+=G(A-u-dd-t)*at(-u,t,u)
        return out*h*h
    c=0.; f0=0.; tr=[]
    for st in range(n):
        k1=rate(Q,float(st)); k2=rate(np.maximum(Q-h*k1,0),st+1.); Q=np.maximum(Q-h*(k1+k2)/2,0)
        s=st+1; P=Q[:,0,0]; v=P[n:n+s+1]; w=np.ones(s+1); w[0]=w[-1]=.5
        f1=4*h*(w*v*v[::-1]).sum(); c+=h*(f0+f1)/2; f0=f1
        if s%H==0 or st==n-1: tr.append((s*h,round(c,5)))
    return c,tr
for a in sys.argv[1:]:
    H,S,D=a.split(','); print(a,solve(int(H),float(S),float(D)),flush=True)
