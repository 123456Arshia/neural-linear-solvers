import sys,numpy as np,warnings; warnings.filterwarnings('ignore')
sys.path.insert(0,'/tmp')
from space import *
import pyamg
from pyamg.strength import symmetric_strength_of_connection as soc, classical_strength_of_connection as csoc
from pyamg.aggregation.aggregate import standard_aggregation, pairwise_aggregation
from pyamg.classical import split, interpolate
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options(); C=grids(p.d,p.x,p.y,p.z)[2]
    def go(name,o,Q=None,dim=0):
        S=Setup(p,o,patterns=(lambda l,c:Q) if Q is not None else None); R=simulate(p,S,s,10); out[name]=(int(R.counts[:3].sum()),int(R.counts.sum()),dim)
    go('none',o); go('8 inner',Options(inner=8)); A=matrix(C)
    I=np.arange(34**3).reshape(34,34,34)[INNER].ravel(); A2=A[I][:,I].tocsr(); E=sparse.csr_matrix((np.ones(len(I)),(np.arange(len(I)),I)),shape=(len(I),34**3))
    D=A2.diagonal()
    for th in (0.0,.02,.08,.25):
        S=soc(A2,th); Ag=standard_aggregation(S)[0].tocsr(); T=sparse.csr_matrix(Ag,dtype=float)
        for sm in (0,1):
            P=T
            if sm:
                rho=pyamg.util.linalg.approximate_spectral_radius(sparse.diags(1/D)@A2); P=T-(4/3/rho)*(sparse.diags(1/D)@(A2@T))
            Q=ortho2((P.T@E).tocsr(),A); go(f'SA {th} smooth {sm}',o,Q,P.shape[1])
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool: R=list(pool.map(job,(6000,6001,6004)))
    for k in R[0][1]: print('%-20s'%k,[r[1][k] for r in R])
