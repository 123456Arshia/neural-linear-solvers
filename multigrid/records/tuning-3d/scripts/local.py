import sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
from composite.solver3 import *; from composite.solver3 import coarse_product,coarse_lanczos,slowest
from composite.kernels3 import sweep
from composite.problems3 import *
sys.path.insert(0,'/tmp')
def ortho(V,C,cut=1e-9):
    AV=np.stack([coarse_product(C,v) for v in V]); s=1/np.sqrt((V*AV).sum(1)); V=V*s[:,None]; AV=AV*s[:,None]; G=V@AV.T; e,Q=np.linalg.eigh((G+G.T)/2); ok=e>cut*e[-1]; S=(Q[:,ok]/np.sqrt(e[ok])).T; return S@V,S@AV
def truth(levels,inverse,C,o,K,dig):
    from composite.solver3 import coarse_cycle
    N=C[...,0].size; Q=np.zeros((dig,N)); AQ=np.zeros((dig,N)); H=np.zeros((dig,dig)); v=np.zeros(C.shape[:3]); v[INNER]=np.random.default_rng(0).standard_normal((32,)*3); v=v.ravel()
    for j in range(dig):
        for _ in range(2): v=v-(AQ[:j]@v)@Q[:j]
        a=coarse_product(C,v); s=np.sqrt(v@a); Q[j]=v/s; AQ[j]=a/s
        levels[1][7][:]=AQ[j].reshape(C.shape[:3]); coarse_cycle(levels,inverse,o.cycles,o.twice_from); v=levels[1][8].ravel().astype(float); H[:j+1,j]=AQ[:j+1]@v
    H=np.triu(H)+np.triu(H,1).T; w,S=np.linalg.eigh(H); return S[:,:K].T@Q,S[:,:K].T@AQ,w[:K]
def localise(V,vals,C,b,m,smooth):
    n=32; B=V.reshape(len(V),n+2,n+2,n+2)[(slice(None),*INNER)]; out=[]
    w=np.zeros((n+2,)*3); w[INNER]=1/C[INNER][...,13]; z=np.zeros_like(w)
    for i in range(0,n,b):
        for j in range(0,n,b):
            for k in range(0,n,b):
                X=B[:,i:i+b,j:j+b,k:k+b].reshape(len(V),-1); D=np.sqrt(C[INNER][...,13][i:i+b,j:j+b,k:k+b].ravel()); u,s,vt=np.linalg.svd(X*D,full_matrices=False)
                for r in range(m):
                    if s[r]<1e-6*s[0]: break
                    e=np.zeros((n+2,)*3); e[1+i:1+i+b,1+j:1+j+b,1+k:1+k+b]=(vt[r]/D).reshape(b,b,b)
                    for _ in range(smooth): sweep(C,w,z,e,False)
                    out.append(e.ravel())
    return np.array(out)
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options()
    def go(name,o,pat=None):
        S=Setup(p,o,patterns=pat); R=simulate(p,S,s,10); out[name]=(int(R.counts[:3].sum()),int(R.counts.sum())); return S
    S=go('none',o); levels,inverse=S.data[:2]; C=S.data[0][1][4].astype(float)
    from composite.setup3 import grids
    C=grids(p.d,p.x,p.y,p.z)[2]
    V,AV,vals=truth(levels,inverse,C,o,96,200)
    for K in (32,64,96): go(f'true {K}',o,lambda l,c,K=K:(V[:K],AV[:K]))
    out['lambda 1,16,32,64,96']=tuple(vals[[0,15,31,63,95]].round(2))
    for b,m,sm in ((8,2,1),(8,4,1),(8,8,1),(4,1,1),(4,2,1)):
        L=ortho(localise(V[:64],vals,C,b,m,sm),C); go(f'local block {b} x{m} smooth{sm} (dim {(32//b)**3*m})',o,lambda l,c:L)
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: R=list(pool.map(job,range(6000,6008)))
    for k in R[0][1]:
        v=np.array([r[1][k] for r in R]); b=np.array([r[1]['none'] for r in R])
        print('%-40s'%k,v.tolist() if 'lambda' in k else '3 steps: %s 10: %s rel %.2f %.2f'%(v[:,0],v[:,1],*np.exp(np.log(v/b).mean(0))),flush=True)
