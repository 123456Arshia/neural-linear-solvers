import sys,numpy as np
sys.path.insert(0,'/tmp')
from local import *
from scipy import ndimage
from composite.setup3 import grids
N=32
def hats(s):
    """trilinear hats with spacing s, nodes at cell-centre lattice from -.. covering"""
    x=(np.arange(N)+.5)/s; nodes=np.arange(N//s+1); H=np.maximum(0,1-np.abs(x[None]-nodes[:,None])); return H
def patches(s):
    H=hats(s); m=len(H)
    for a in range(m):
        for b in range(m):
            for c in range(m):
                idx=[np.flatnonzero(H[q]) for q in (a,b,c)]
                yield np.ix_(*idx),np.einsum('i,j,k->ijk',H[a][idx[0]],H[b][idx[1]],H[c][idx[2]])
def space(p,C,s,kind,phi=None,m=0):
    hot=p.k>10**(-np.log10(p.contrast)/2); out=[]
    # fraction-based coarse field: second-grid cell value at kept cell
    L=hot[::2,::2,::2]; D=np.sqrt(C[INNER][...,13])
    def add(ix,v):
        if (v!=0).sum()>0: e=np.zeros((N+2,)*3); t=e[INNER]; t[ix]=v; e[INNER]=t; out.append(e.ravel())
    for ix,h in patches(s):
        l=L[ix]
        if kind=='one': add(ix,h)
        if kind=='phase': add(ix,h*l); add(ix,h*~l)
        if kind=='hot': add(ix,h*l)
        if kind=='islands':
            lab,n=ndimage.label(l); size=ndimage.sum(l,lab,range(1,n+1)) if n else []
            for r in np.argsort(-np.array(size))[:m]: add(ix,h*(lab==r+1))
        if kind=='svd':
            X=np.array([q[ix].ravel() for q in phi])*(D[ix]*h).ravel(); u,S,vt=np.linalg.svd(X,full_matrices=False)
            for r in range(min(m,len(S))):
                if S[r]>1e-3*S[0]: add(ix,(vt[r]/np.where(D[ix].ravel()>0,D[ix].ravel(),1)).reshape(h.shape))
    return sparse.vstack([sparse.csr_matrix(e[None]) for e in out])
from scipy import sparse
from composite.kernels3 import OFFSETS
def matrix(C):
    n=C.shape[0]; N3=n**3; idx=np.arange(N3).reshape(n,n,n)[INNER].ravel(); D=C[INNER].reshape(-1,27); rows=[];cols=[];vals=[]
    for t,(a,b,c) in enumerate(OFFSETS): rows.append(idx); cols.append(idx+(a*n+b)*n+c); vals.append(D[:,t]*(1 if t==13 else -1))
    return sparse.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N3,N3))
def ortho2(B,A,cut=1e-9):
    B=sparse.csr_matrix(B); AB=(A@B.T).T.tocsr(); d=1/np.sqrt(np.asarray(B.multiply(AB).sum(1)).ravel()); B=sparse.diags(d)@B; AB=sparse.diags(d)@AB
    G=(B@AB.T).toarray(); e,Q=np.linalg.eigh((G+G.T)/2); ok=e>cut*e[-1]; S=(Q[:,ok]/np.sqrt(e[ok])).T; return (B.T@S.T).T.astype(np.float32),(AB.T@S.T).T.astype(np.float32)
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options(); S=Setup(p,o); C=grids(p.d,p.x,p.y,p.z)[2]
    def go(name,o,pat=None):
        S=Setup(p,o,patterns=pat); R=simulate(p,S,s,10); out[name]=(int(R.counts[:3].sum()),int(R.counts.sum()))
    go('none',o); go('5 inner',Options(inner=5))
    A=matrix(C); V,AV,vals=truth(S.data[0],S.data[1],C,o,96,170); phi=V.reshape(-1,N+2,N+2,N+2)[(slice(None),*INNER)]
    for sp in (8,4):
        for kind,m in (('one',0),('phase',0),('islands',4),('svd',2),('svd',4),('svd',8)):
            if sp==4 and m>2: continue
            B=space(p,C,sp,kind,phi,m); Q=ortho2(B,A); go(f'spacing {sp} {kind} {m or ""}',o,lambda l,c:Q)
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool: R=list(pool.map(job,(6000,6001,6002,6004,6007,6009)))
    for k in R[0][1]:
        v=np.array([r[1][k] for r in R]); b=np.array([r[1]['none'] for r in R])
        print('%-40s'%k,'3 steps: %s 10: %s rel %.2f %.2f'%(v[:,0],v[:,1],*np.exp(np.log(v/b).mean(0))),flush=True)
