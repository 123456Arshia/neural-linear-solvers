import sys,numpy as np,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/tmp')
from space import matrix
from composite.solver3 import *; from composite.solver3 import add_spot,coarse_cycle
from composite.problems3 import *; from composite.setup3 import grids
from concurrent.futures import ProcessPoolExecutor
import pyamg
from pyamg.gallery import poisson
def run(p,s,steps,data,coarse,fine=2):
    levels=data[0]; d,x,y,z,_,w,W,f,u,rest=levels[0]; sh=p.d.shape
    def M(r,out):
        f[:]=r; first_sweeps(d,x,y,z,w,f,u)
        for _ in range(fine-1): half_sweep(d,x,y,z,w,f,u,0); half_sweep(d,x,y,z,w,f,u,1)
        residual(d,x,y,z,f,u,rest); restrict(W,rest,levels[1][7]); coarse(levels); prolong(W,levels[1][8],u)
        for _ in range(fine): half_sweep(d,x,y,z,w,f,u,1); half_sweep(d,x,y,z,w,f,u,0)
        out[:]=u
    past=[p.start.copy() for _ in range(3)]; counts=[]; F=(p.d,p.x,p.y,p.z); r,h=np.zeros(sh),np.zeros(sh)
    for t in range(steps):
        b=past[2]+p.loads[0]; add_spot(s[t],b); x0=3*(past[2]-past[1])+past[0] if t>1 else 2*past[2]-past[1]
        residual(*F,b,x0,r); nb=np.sqrt(dot(b,b)); k=0; first=True; pp,q=np.zeros(sh),np.zeros(sh); rz=0
        while np.sqrt(dot(r,r))>1e-8*nb and k<200:
            M(r,h); old,rz=rz,dot(r,h); al=rz/advance(*F,h,0. if first else rz/old,pp,q); first=False; update(al,pp,q,x0,r); k+=1
        counts.append(k); past=[past[1],past[2],x0]
    return counts
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options(); S=Setup(p,o); C=grids(p.d,p.x,p.y,p.z)[2]
    def go(name,c,info='',fine=2): R=run(p,s,10,S.data,c,fine); out[name]=(sum(R[:3]),sum(R),info)
    go('geometric',lambda l: coarse_cycle(l,S.data[1],2,2))
    A=matrix(C); I=np.arange(34**3).reshape(34,34,34)[INNER].ravel(); A2=A[I][:,I].tocsr(); A2.sort_indices()
    def use(ml,cycle='V'):
        def c(l):
            b=l[1][7][INNER].ravel().astype(float); l[1][8][:]=0; l[1][8][INNER]=ml.solve(b,x0=np.zeros_like(b),tol=1e-30,maxiter=1,cycle=cycle).reshape(32,32,32)
        return c
    gs=dict(presmoother=('gauss_seidel',{'sweep':'forward'}),postsmoother=('gauss_seidel',{'sweep':'backward'}),max_coarse=400)
    def info(ml): return [l.A.shape[0] for l in ml.levels],round(ml.operator_complexity(),2)
    for th in (.005,.01,.02,.04,.08):
        ml=pyamg.smoothed_aggregation_solver(A2,strength=('symmetric',{'theta':th}),max_levels=6,**gs); go(f'SA {th} V',use(ml),info(ml))
        if th in (.02,): go(f'SA {th} W',use(ml,'W'),info(ml)); go(f'SA {th} V 1 pass',use(ml),info(ml),1)
        ml=pyamg.smoothed_aggregation_solver(A2,strength=('symmetric',{'theta':th}),smooth=None,max_levels=6,**gs); go(f'unsmoothed {th} W',use(ml,'W'),info(ml))
    for th in (.25,.5):
        ml=pyamg.ruge_stuben_solver(A2,strength=('classical',{'theta':th}),max_levels=6,**gs); go(f'RS {th} V',use(ml),info(ml))
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: R=list(pool.map(job,(6000,6001,6004,6007)))
    for k in R[0][1]: print('%-20s'%k,[r[1][k][:2] for r in R],[r[1][k][2] for r in R][1:3])
