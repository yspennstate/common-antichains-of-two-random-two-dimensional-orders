"""Exponents for the upper bound. Usage: python upper.py 2.59 0.025
lam(s,th,m) = int_0^1 dt int int e^{-K(g+k)} / [(K+th g+t m k)(K+th k+t m g)] dg dk,  K = 1-s.
The fraction is convex and decreasing in each of t, g, k separately, so replacing it by chords (piecewise linear
interpolation) between nodes gives an upper bound; beyond the last node G it is at most its value at G.
Weights: Decimal exp (correctly rounded, 40 digits), rounded up. Sums of positive float64 terms: relative error < 1e-10, added at the end."""
import numpy as np,sys
from decimal import Decimal as D,getcontext
getcontext().prec=40
UP=1+1e-10
nod=[0,.1,.2,.35,.5,.7,.9,1.15,1.4,1.7,2,2.4,2.8,3.3,3.8,4.4,5,5.8,6.6,7.5,8.5,10,12,14,17,20]
nodD=[D(str(x)) for x in nod]; g=np.array(nod); T=np.linspace(0,1,9); tw=np.full(9,1/8); tw[0]=tw[-1]=1/16   # dyadic, exact
WC={}
def weights(s):   # s a decimal string
    if s in WC: return WC[s]
    K=1-D(s); w=[D(0)]*len(nodD)
    for a in range(len(nodD)-1):
        x,y=nodD[a],nodD[a+1]; d=y-x; ex=(-K*x).exp(); ey=(-K*y).exp()
        I0=(ex-ey)/K                     # int e^{-Kg}
        I1=(ex-ey)/K**2-d*ey/K           # int (g-x)e^{-Kg}
        w[a]+=I0-I1/d; w[a+1]+=I1/d
    w[-1]+=(-K*nodD[-1]).exp()/K
    W=np.array([float(z)*(1+1e-14) for z in w]); assert (W>0).all(); WC[s]=W; return W
def lam(s,th,m):
    W=weights(s); K=1-float(s); k0=K*(1-1e-15)
    A=(k0+th*g[:,None,None]+T*m*g[None,:,None]); Q=1/(A*A.transpose(1,0,2))
    return float(np.einsum('i,j,t,ijt->',W,W,tw,Q,optimize=['einsum_path',(0,3),(0,2),(0,1)]))*UP
def Fb(s,th,v,m):  # upper bound of (1/2)log lam - 2s + th v as Decimal->float rounded up
    return float(D(lam(s,th,m)).ln()/2-2*D(s)+D(th)*D(v))+1e-12
if __name__=="__main__":
    C0=float(sys.argv[1]); dv=float(sys.argv[2])
    tv=[.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1.0]; 
    # tilt parameters: coarse optimum at m = 2*.9/C0^3
    m0=1.8/C0**3; ts=[];tt=[]; s,th=.6,1.2
    for v in tv:
        best=None; step=.1
        cur=Fb("%.3f"%s,round(th,3),v,m0)
        while step>.004:
            mv=False
            for ds,dt in((step,step),(-step,-step),(step,0),(-step,0),(0,step),(0,-step)):
                a,b=round(s+ds,3),round(th+dt,3)
                if not(0<=a<.9 and b>=0): continue
                c=Fb("%.3f"%a,b,v,m0)
                if c<cur-1e-9: s,th,cur=a,b,c; mv=True; break
            if not mv: step/=2
        ts.append(s);tt.append(th)
    print("(v, s, theta):",list(zip(tv,ts,tt)))
    n=int(round(.5/dv)); lo=[.5+dv*i for i in range(n)]+[1.]
    sp=["%.3f"%np.interp(v+dv,tv,ts) for v in lo[:-1]]+["%.3f"%ts[-1]]
    tp=[round(float(np.interp(v+dv,tv,tt)),3) for v in lo[:-1]]+[0.]
    hi=[v+dv for v in lo[:-1]]+[0.]
    V=np.array(lo); c=C0
    small=min(Fb("%.3f"%a,b,.5,0.) for a,b in((ts[1],tt[1]),(ts[2],tt[2]))); print("Psi(1/2,0) <=",small)
    while c<2.73:
        w=None
        for st in (.02,.01,.005,.0025,.001):
            c2=c+st; q=c2**-3*(1-1e-15); base=float(3-3*D(c).ln())+1e-12
            J=np.array([[Fb(sp[a],tp[a],hi[a],2*lo[b]*q*(1-1e-15)) for b in range(n+1)] for a in range(n+1)])
            E=base-np.outer(V,V)*q+J+J.T; w=E.max()+1e-11
            if w<0 and base+small<0: break
        print("k/n^(1/3) in [%.4f,%.4f]: exponent <= %.5f, small cells %.3f"%(c,c2,w,base+small),flush=True)
        if w>=0 or base+small>=0: sys.exit("FAILS")
        c=c2
    print("COVERED: every k/n^(1/3) in [%.2f, 2.73]"%C0)
