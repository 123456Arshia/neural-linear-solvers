import sys,time,numpy as np;sys.path.insert(0,'/tmp/plan')
from timed import *
p=make('train',5000,64);data=box_setup(p.d,p.x,p.y,p.z,**W);f32=lambda a:a.astype(np.float32)
d32=(tuple(tuple(f32(a) for a in l) for l in data[0]),f32(data[1]),data[2],data[3])
r=np.zeros_like(p.d);r[I]=np.random.default_rng(0).standard_normal((64,)*3);o=np.zeros_like(r);r3,o3=f32(r),f32(o);q=o.copy();v=r.copy();u=o.copy()
L=data[0][0];d,x,y,z,C,w,Wt,ff,uu,rest=L
tests={'apply 1 sweep':lambda:apply2(data,r,o,1),'committed box_apply':lambda:box_apply(data,r,o),'apply 2 sweeps':lambda:apply2(data,r,o,2),'apply 1 sweep f32':lambda:apply2(d32,r3,o3,1),'apply 2 sweeps f32':lambda:apply2(d32,r3,o3,2),
'cg rest':lambda:(advance(p.d,p.x,p.y,p.z,r,.5,v,q),update(1e-9,v,q,u,o),dot(r,o)),'first_sweeps':lambda:first_sweeps(d,x,y,z,w,ff,uu),'residual':lambda:residual(d,x,y,z,ff,uu,rest),'restrict':lambda:restrict(Wt,rest,data[0][1][7]),'prolong':lambda:prolong(Wt,data[0][1][8]*0,uu),'last two half sweeps':lambda:(half_sweep(d,x,y,z,w,ff,uu,1),half_sweep(d,x,y,z,w,ff,uu,0))}
best={k:9e9 for k in tests}
for rep in range(40):
    for k,g in tests.items():
        t=time.perf_counter();g();best[k]=min(best[k],1e3*(time.perf_counter()-t)) if rep else 9e9
for k,v in best.items(): print('%-24s %.2f ms'%(k,v))
