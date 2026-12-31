import sys;sys.path.insert(0,'/tmp/plan')
import bounds as B, numpy as np
from timed import moving
from composite.problems3 import make, INNER as I
from composite.kernels3 import box_setup
for num in map(int,sys.argv[1:]):
    p=make('val',num,64);data=box_setup(p.d,p.x,p.y,p.z,**B.W);L=moving(p,12,num);h=[p.start.copy()]*3;fs=[];g=[];M=B.precond(data)
    for t in range(6):
        f=h[2]+L(t);u=3*(h[2]-h[1])+h[0] if t>=2 else h[2].copy();fs.append(f);g.append(u);k,u=B.cg(p,f,u,B.precond(data,2));h=[h[1],h[2],u]
    T=(4,5);c=lambda M,*v:float(np.mean([B.cg(p,fs[t],g[t],M,*v)[0] for t in T]));o=dict(num=num,one=c(M),two=c(B.precond(data,2)),four=c(B.precond(data,4)),coarse_exact=c(B.precond(data,2,8)))
    M2=B.precond(data,2);w,V,AV=B.modes(p,M2,60,32);o['low']=w[:5].round(3).tolist()
    for k in (4,16,32):o[f'two+deflate{k}']=c(M2,V[:,:k],AV[:,:k])
    print(p.pattern,round(float(np.log10(p.contrast)),1),round(float(np.log10(p.dt)),1),o,flush=True)
