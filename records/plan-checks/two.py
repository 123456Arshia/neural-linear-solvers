import sys,numpy as np
from composite.problems import make
import composite.kernels as K, scipy.sparse.linalg as sla
# 2D: how well do the last 12 solutions predict the next one? Exact solutions, so only the guess is judged.
for num in range(7000,7006):
    p=make('train',num,256); A=p.matrix().tocsc(); lu=sla.splu(A,permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True)); I=np.s_[1:-1,1:-1]; S=60; a=p.amplitude(S); h=[p.start[I].ravel()]; L=[l[I].ravel() for l in p.loads]; ex=[];pr=[]
    for t in range(S):
        f=h[-1]+sum(c*l for c,l in zip(a[t],L)); u=lu.solve(f); w=np.linalg.norm(f)
        if t>=12:
            g=3*(h[-1]-h[-2])+h[-3]; Q=np.linalg.qr(np.stack(h[-12:],1))[0]; AQ=A@Q; c=np.linalg.solve(Q.T@AQ,Q.T@f)
            ex.append(np.linalg.norm(f-A@g)/w); pr.append(np.linalg.norm(f-AQ@c)/w)
        h.append(u)
    print(p.pattern,'residual of guess, median of steps 13-60: extrapolation %.1e, projection on last 12 %.1e'%(np.median(ex),np.median(pr)),'steps already below 1e-8: %d of %d'%((np.array(pr)<1e-8).sum(),len(pr)),flush=True)
