import sys,json,numpy as np
sys.path.insert(0,'/tmp')
from local import truth
from composite.solver3 import *; from composite.problems3 import *; from composite.local3 import *
from composite.setup3 import grids
from concurrent.futures import ProcessPoolExecutor
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}
    def go(name,o,B=None):
        S=Setup(p,o,blocks=(lambda C:B) if B is not None else None); out[name]=simulate(p,S,s,10).counts.tolist()
    o=Options(); S=Setup(p,o); C=grids(p.d,p.x,p.y,p.z)[2]
    go('2 passes',o); go('3 inner',Options(inner=3)); go('8 inner',Options(inner=8)); go('8 inner 1 pass',Options(inner=8,fine=1)); go('8 inner 3 pass',Options(inner=8,fine=3))
    V,AV,vals=truth(S.data[0],S.data[1],C,o,192,320); V=V.reshape(-1,34,34,34)[(slice(None),*INNER)]; D=C[INNER][...,13]
    out['vals']=vals[[0,8,16,32,64,96,128,191]].round(3).tolist()
    for K,m in ((64,4),(64,8),(96,8),(192,8),(192,4),(192,12)):
        B=localise(V[:K],D,m); go(f'true {K} cut {m}',o,B)
        if (K,m)==(192,8):
            go('192/8 1 pass',Options(fine=1),B); go('192/8 W2',Options(twice_from=1),B); go('192/8 3 pass',Options(fine=3),B); go('192/8 2 inner',Options(inner=2),B)
    lam=1/np.maximum(vals,1e-3)
    for pw in (.25,.5): go(f'weighted {pw} 192 cut 8',o,localise(V*lam[:,None,None,None]**pw,D,8)); go(f'weighted {pw} 192 cut 4',o,localise(V*lam[:,None,None,None]**pw,D,4))
    return num,out
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool: R=list(pool.map(job,range(6000,6008)))
    json.dump(R,open('/tmp/t3/oracle.json','w'))
    b=np.array([[sum(r[1]['2 passes'][:3]),sum(r[1]['2 passes'])] for r in R])
    for k in R[0][1]:
        if k=='vals':
            for r in R: print(r[1][k])
            continue
        v=np.array([[sum(r[1][k][:3]),sum(r[1][k])] for r in R]); print('%-26s'%k,v[:,1],'rel 3/10: %.3f %.3f'%tuple(np.exp(np.log(v/b).mean(0))))
