import sys,glob,re,numpy as np,torch
from composite.solver3 import *; from composite.problems3 import *
from concurrent.futures import ProcessPoolExecutor
SW=(0.8,1.15,1.3,0.9)
def job(a):
    fam,num=a; p=make('train',num,family=fam); s=moving_spot('train',num,30); out={}
    def go(name,o,ch=None,pa=None): c=simulate(p,Setup(p,o,choose=ch,passes=pa),s,30).counts; out[name]=(int(c[:10].sum()),int(c.sum()))
    kinds={'V':{},'8 inner':dict(inner=8),'follow W2':dict(follow=.02,twice_from=1),'follow 2 inner':dict(follow=.02,inner=2),'W2 2 inner':dict(twice_from=1,inner=2)}
    for k,o in kinds.items(): go('swing '+k,Options(swing=SW,**o))
    f=torch.load(f'/tmp/t3/opt-{fam}-{num}-wW-2.pt'); w=[v.numpy() for v in f['w']]; W=f['W'].numpy()
    def ch(k,mat,mass,loss,Wk):
        if k==0: Wk[INNER]=W
        return np.ones_like(mass)[INNER]
    for k,o in kinds.items(): go('fitted '+k,Options(**o),ch,lambda: w)
    return a,out
if __name__=='__main__':
    todo=[(f,k) for f in ('mixed','fibres') for k in (6000,6001,6002)]
    with ProcessPoolExecutor(4) as pool: R=list(pool.map(job,todo))
    for a,o in R: print(a,o)
