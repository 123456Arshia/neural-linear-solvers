import sys,re,numpy as np,types
sys.path.insert(0,'/tmp')
import composite.kernels3 as K3
import full
# patch: grids >= 1 use all weights
src=open('composite/solver3.py').read()
a=src.index('def coarse_cycle('); b=src.index('def with_patterns(')
src=src[:a]+src[a:b]+src[b:]
src=src.replace('from heat.fast import jit','from heat.fast import jit\nfrom full import restrict_all, prolong_all')
g=open('composite/setup3.py').read().replace('restrict(W, mass, coarse)','restrict(W, mass, coarse)').replace('from heat.fast import jit','from heat.fast import jit\nfrom full import restrict_all')
open('/tmp/setup3f.py','w').write(g); open('/tmp/solver3f.py','w').write(src.replace('from composite.setup3 import','from setup3f import'))
from solver3f import *; import setup3f
from composite.problems3 import *
from space import matrix
from scipy import sparse
from scipy.sparse.linalg import splu
from composite.kernels3 import sweep
from concurrent.futures import ProcessPoolExecutor
from local import truth
n=32; m=16
cells=np.indices((n,)*3).reshape(3,-1).T
node=np.stack([((cells//2)+[(q>>2)&1,(q>>1)&1,q&1])@[(m+1)**2,m+1,1] for q in range(8)],1)  # 17^3 lattice, last is border
out_=np.stack([(((cells//2)+[(q>>2)&1,(q>>1)&1,q&1])>=m).any(1) for q in range(8)],1)
bits=cells%2@[4,2,1]; out_|=np.stack([(q&~bits)!=0 for q in range(8)],1)
def Pmat(W): return sparse.csr_matrix((W.ravel(),(np.repeat(np.arange(n**3),8),node.ravel())),shape=(n**3,(m+1)**3))
def fit(W0,V,D,its=10,mu=1e-3,sums=None):
    """V (count, cells), importance is already in its size. ALS on || V - P c ||_D"""
    W=W0.copy(); hist=[]; s=W0.sum(1)
    for it in range(its):
        P=Pmat(W); M=(P.T@sparse.diags(D)@P); M=M+sparse.diags(np.full(M.shape[0],1e-10*M.diagonal().max())); c=splu(M.tocsc()).solve(np.asarray(P.T@(D[:,None]*V.T)))  # nodes x count
        hist.append(float((D[:,None]*(V.T-P@c)**2).sum()))
        X=c[node]  # cells,8,count
        X=np.where(out_[:,:,None],0,X)
        G=np.einsum('iqk,ipk->iqp',X,X); r=np.einsum('iqk,ki->iq',X,V); t=np.trace(G,axis1=1,axis2=2)/8+1e-300
        G=G/t[:,None,None]; r=r/t[:,None]
        G=G+mu*np.eye(8)+1e3*np.ones((8,8))+1e6*np.eye(8)*out_[:,None,:]; r=r+mu*W+1e3*s[:,None]
        W=np.linalg.solve(G,r[:,:,None])[:,:,0]; W[out_]=0
    return W,hist
def smooth_vectors(C,count,sweeps,rng):
    w=np.zeros(C.shape[:3]); w[INNER]=1/C[INNER][...,13]; z=np.zeros_like(w); out=[]
    for _ in range(count):
        e=np.zeros_like(w); e[INNER]=rng.standard_normal((n,)*3)/np.sqrt(C[INNER][...,13])
        for _ in range(sweeps): sweep(C,w,z,e,False); sweep(C,w,z,e,True)
        out.append(e.ravel()/np.sqrt(e.ravel()@coarse_product(C,e.ravel())))
    return np.array(out)
def job(num,fam='fibres'):
    p=make('train',num,family=fam); s=moving_spot('train',num,10); out={}; o=Options(); keepW={}
    def go(name,o,ch=None):
        S=Setup(p,o,choose=ch)
        try: out[name]=int(simulate(p,S,s,10,most=100).counts.sum())
        except ZeroDivisionError: out[name]=-1
        return S
    def grab(k,mat,mass,loss,W): keepW[k]=(W.copy(),mat); return np.ones_like(mass)[INNER]
    S=go('2 passes',o,grab); go('W cycle',Options(twice_from=1)); go('follow .02',Options(follow=.02)); go('8 inner',Options(inner=8)); C=keepW[1][1]; W0=keepW[1][0][INNER].reshape(-1,8); D=C[INNER][...,13].ravel()
    I=np.arange(34**3).reshape(34,34,34)[INNER].ravel()
    V=truth(S.data[0],S.data[1],C,o,192,320)[0][:,I]
    R=smooth_vectors(C,192,10,np.random.default_rng(0))[:,I]
    def use(W):
        def ch(k,mat,mass,loss,Wk):
            if k==1: Wk[INNER]=W.reshape(n,n,n,8)
            return np.ones_like(mass)[INNER]
        return ch
    go('box again',o,use(W0))
    for name,X in (('true',V),('smooth',R),('both',np.concatenate([V,R]))):
        for its,mu in ((1,1e-1),(1,1e-3),(10,1e-1),(10,1e-3)):
            W,h=fit(W0,X,D,its,mu); go(f'{name} its {its} mu {mu}',o,use(W)); out[f'{name} its {its} mu {mu}']=(out[f'{name} its {its} mu {mu}'],round(h[-1]/h[0],3))
            if (its,mu)==(10,1e-3): go(f'{name} {its} {mu} W cycle',Options(twice_from=1),use(W))
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: Q=list(pool.map(job,(6000,6001,6004,6007)))
    for k in Q[0][1]: print('%-30s'%k,[r[1][k] for r in Q])
