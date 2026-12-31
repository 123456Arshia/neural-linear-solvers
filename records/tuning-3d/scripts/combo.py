import sys,numpy as np,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/tmp')
from pure import *
from scipy import sparse
import scipy.linalg as sl
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options(); S=Setup(p,o); C=grids(p.d,p.x,p.y,p.z)[2]
    lev=S.data[0]; inv=S.data[1]; low=lev[1:]; C4,w4,W4,f4,u4,r4=lev[1][4:10]
    def go(name,c,cost,info='',fine=2): R=run(p,s,10,S.data,c,fine); out[name]=(sum(R[:3]),sum(R),info,cost)
    go('geometric V',lambda l: coarse_cycle(l,inv,2,2),1.17); go('geometric W',lambda l: coarse_cycle(l,inv,2,1),2.6)
    A=matrix(C); I=np.arange(34**3).reshape(34,34,34)[INNER].ravel(); A2=A[I][:,I].tocsr(); A2.sort_indices()
    def geo(r,u):  # 16^3 and below
        restrict(W4,r,low[1][7]); coarse_cycle(low,inv,2,1); prolong(W4,low[1][8],u)
    for th in (.01,.02,.04):
        ml=pyamg.smoothed_aggregation_solver(A2,strength=('symmetric',{'theta':th}),max_levels=6,presmoother=('gauss_seidel',{'sweep':'forward'}),postsmoother=('gauss_seidel',{'sweep':'backward'}),max_coarse=400)
        P=ml.levels[0].P.tocsr(); Ac=ml.levels[1].A; R=P.T.tocsr(); info=(P.shape[1],round(P.nnz/32768,1),round(Ac.nnz/Ac.shape[0]))
        sub=pyamg.multilevel.MultilevelSolver(ml.levels[1:],coarse_solver='pinv')
        lu=sparse.linalg.splu(Ac.tocsc())
        def alg(r,u,exact=False):
            b=R@r[INNER].ravel().astype(float); e=lu.solve(b) if exact else sub.solve(b,x0=np.zeros_like(b),tol=1e-30,maxiter=1)
            u[INNER]+=(P@e).reshape(32,32,32).astype(u.dtype)
        rr=np.zeros_like(f4)
        def res(f,u): coarse_residual(C4,f,u,rr); return rr
        def mk(order,exact=False):
            def c(l):
                f=f4.copy(); u=np.zeros_like(f)
                for a in order:
                    if a=='S': sweep(C4,w4,f,u,False)
                    elif a=='s': sweep(C4,w4,f,u,True)
                    elif a=='G': geo(res(f,u).copy(),u)
                    elif a=='A': alg(res(f,u).copy(),u,exact)
                    elif a=='+': q=res(f,u).copy(); geo(q,u); alg(q,u,exact)
                u4[:]=u
            return c
        c={'S':.62,'s':.62,'G':.6,'A':1.2,'+':1.55}
        for order in ('SAs','SSAss','S+s','SGAGs','SAGAs','ASGsA','SSGAGss'):
            go(f'{th} {order}',mk(order),round(sum(c[a] for a in order)-.32,2),info)
        go(f'{th} ASGsA exact',mk('ASGsA',True),0,info); go(f'{th} SAGAs exact',mk('SAGAs',True),0,info)
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: R=list(pool.map(job,(6000,6001,6004,6007)))
    b=np.array([r[1]['geometric V'][1] for r in R])
    for k in R[0][1]: v=np.array([r[1][k][1] for r in R]); q=np.exp(np.log(v/b).mean()); print('%-20s'%k,v,'rel %.2f  each %.1f time %.2f'%(q,7.8+R[0][1][k][3],q*(7.8+R[0][1][k][3])),[r[1][k][2] for r in R][:3])
