import sys,numpy as np
sys.path.insert(0,'/tmp')

from space import *
from composite.local3 import localise as loc, to_blocks, nodes as nd
def job(num):
    p=make('train',num,family='fibres'); s=moving_spot('train',num,10); out={}; o=Options(); S=Setup(p,o); C=grids(p.d,p.x,p.y,p.z)[2]
    def go(name,o,pat=None,blocks=None):
        S=Setup(p,o,patterns=pat,blocks=blocks); R=simulate(p,S,s,10); out[name]=(int(R.counts[:3].sum()),int(R.counts.sum()))
    go('none',o); A=matrix(C)
    for K,dig in ((96,170),(96,320),(192,320)):
        V,AV,vals=truth(S.data[0],S.data[1],C,o,K,dig); phi=V.reshape(-1,N+2,N+2,N+2)[(slice(None),*INNER)]
        B=space(p,C,8,'svd',phi,8); Q=ortho2(B,A); go(f'old {K} {dig}',o,lambda l,c:Q)
        B2=loc(phi,C[INNER][...,13],8); go(f'new {K} {dig}',o,None,lambda c:B2)
    return num,out
with ProcessPoolExecutor(3) as pool: R=list(pool.map(job,(6000,6001,6004)))
for k in R[0][1]: print(k,[r[1][k] for r in R])
