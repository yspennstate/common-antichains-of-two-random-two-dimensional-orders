"""Writes figure.tex: 1000 random points in both orders and a common antichain found by local search."""
import numpy as np
from local_search import search
rng=np.random.default_rng(1); n=1000; U1,V1,U2,V2=rng.random((4,n))
x,X,y,Y=U1,1-V1,U2,1-V2
g,m,k=search(x,y,X,Y,abs(X-x)+abs(Y-y),rng,20000)
out=["%% greedy set: %d, common antichain shown: %d"%(g,m)]
for j,(u,v) in enumerate(((U1,V1),(U2,V2))):
    out.append("\\begin{scope}[shift={(%.1f,0)}]"%(7*j)); out.append("\\draw (0,0) rectangle (6,6);")
    out.append("\\foreach \\p in {%s} \\fill[black!28] \\p circle (0.6pt);"%",".join("(%.2f,%.2f)"%(6*a,6*b) for a,b in zip(u,v)))
    s=k[np.argsort(u[k])]; out.append("\\draw[thin] "+" -- ".join("(%.2f,%.2f)"%(6*u[i],6*v[i]) for i in s)+";")
    out.append("\\foreach \\p in {%s} \\fill \\p circle (1.7pt);"%",".join("(%.2f,%.2f)"%(6*u[i],6*v[i]) for i in s))
    out.append("\\node[below] at (3,0) {$U^%d$}; \\node[left] at (0,3) {$V^%d$};"%(j+1,j+1)); out.append("\\end{scope}")
open("figure.tex","w",newline="\n").write("\n".join(out)+"\n"); print(g,m)
