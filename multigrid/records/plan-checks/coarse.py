import sys;sys.path.insert(0,'/tmp/plan')
import bounds as B, numpy as np
from timed import moving
from composite.problems3 import make
from composite.kernels3 import box_setup
for num in map(int,sys.argv[1:]):
    p=make('train',num,64);data=box_setup(p.d,p.x,p.y,p.z,**B.W);L=moving(p,24,num);h=[p.start.copy()]*3;fs=[];g=[];M=B.precond(data,2)
    for t in range(20):
        f=h[2]+L(t);u=3*(h[2]-h[1])+h[0] if t>=2 else h[2].copy();fs.append(f);g.append(u);k,u=B.cg(p,f,u,M);h=[h[1],h[2],u]
    c=lambda M:float(np.mean([B.cg(p,fs[t],g[t],M)[0] for t in (3,8,12,15,19)]))
    print(num,p.pattern,dict(two=c(M),twice_on_grid2=c(B.precond(data,2,2)),coarse_exact=c(B.precond(data,2,8)),fine_free=c(B.precond(data,4)),both=c(B.precond(data,4,8))),flush=True)
