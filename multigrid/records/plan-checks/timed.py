"""Timed alone: baseline vs projection on earlier solutions vs two fine sweeps vs float32 conditioner, 100 steps, one training layout per pattern."""
import sys,time,json,numpy as np
from numba import njit
from composite.kernels3 import box_setup,box_apply,first_sweeps,half_sweep,residual,sweep,coarse_residual,restrict,prolong,dot,advance,update
from composite.problems3 import make,INNER as I
W=dict(cycles=2,twice_from=2)
@njit(fastmath=True)
def apply2(data,r,out,sweeps):
    levels,inverse,cycles,twice_from=data; last=len(levels)-1; levels[0][7][:]=r
    visits,k,down=np.zeros(last+1,np.int64),0,True
    while True:
        if down:
            d,x,y,z,C,w,Wt,f,u,rest=levels[k]
            if k==0:
                first_sweeps(d,x,y,z,w,f,u)
                for _ in range(sweeps-1): half_sweep(d,x,y,z,w,f,u,0); half_sweep(d,x,y,z,w,f,u,1)
                residual(d,x,y,z,f,u,rest)
            else: sweep(C,w,f,u,False); coarse_residual(C,f,u,rest)
            k+=1; restrict(Wt,rest,levels[k][7]); levels[k][8][:]=0.0; visits[k]=1
            if k==last:
                m=levels[k][7].shape[0]-2
                levels[k][8][1:-1,1:-1,1:-1]=np.dot(inverse,levels[k][7][1:-1,1:-1,1:-1].copy().reshape(m**3)).reshape((m,m,m)); down=False
        else:
            k-=1; d,x,y,z,C,w,Wt,f,u,rest=levels[k]; prolong(Wt,levels[k+1][8],u)
            if k==0:
                for _ in range(sweeps): half_sweep(d,x,y,z,w,f,u,1); half_sweep(d,x,y,z,w,f,u,0)
                out[:]=u; return
            sweep(C,w,f,u,True)
            if k>=twice_from and visits[k]<cycles: visits[k]+=1; down=True
@njit(fastmath=True)
def cg(d,x,y,z,f,u,data,sweeps,tol,r,h,p,q):
    whole,k=np.sqrt(dot(f,f)),0
    while True:
        residual(d,x,y,z,f,u,r); size=np.sqrt(dot(r,r))
        if size<=tol*whole or k>=300: return k
        first,rz=True,0.0
        while size>0.99*tol*whole and k<300:
            apply2(data,r,h,sweeps); old,rz=rz,dot(r,h); beta=0.0 if first else rz/old; first=False
            size=np.sqrt(update(rz/advance(d,x,y,z,h,beta,p,q),p,q,u,r)); k+=1
def run(p,data,sweeps,project,steps,loads,tol=1e-8,most=20,keep=12):
    hist=[]; n=p.d.shape[0]-2; w=[np.zeros_like(p.d) for _ in range(4)]; h=[p.start.copy()]*3; its=[]; V=np.zeros((most,n**3)); m=0; t0=time.perf_counter(); tp=0.; Ae=np.zeros_like(p.d); zero=np.zeros_like(p.d)
    for t in range(steps):
        f=h[2]+loads(t)
        if project and m:
            a=time.perf_counter(); g=V[:m]@f[I].ravel(); u=np.zeros_like(f); u[I]=(g@V[:m]).reshape(n,n,n); tp+=time.perf_counter()-a; u0=u.copy()
        else:
            u=3*(h[2]-h[1])+h[0] if t>=2 else h[2].copy(); u0=np.zeros_like(u)
        k=cg(p.d,p.x,p.y,p.z,f,u,data,sweeps,tol,*w); its.append(k)
        if project:
            a=time.perf_counter(); hist.append(u[I].ravel()); hist[:]=hist[-keep:]
            if m==most: # rebuild from the last raw solutions
                m=0; Q=np.linalg.qr(np.stack(hist,1))[0]; AQ=np.stack([mul(p,q,Ae,zero,n) for q in Q.T],1); G=Q.T@AQ; ev,S=np.linalg.eigh((G+G.T)/2); V[:len(ev)]=(Q@(S/np.sqrt(ev))).T; m=len(ev)
            elif k:
                e=(u-u0)[I].ravel()
                for _ in range(2):
                    b=mul(p,e,Ae,zero,n); e=e-(V[:m]@b)@V[:m]
                b=mul(p,e,Ae,zero,n); s=e@b
                if s>0: V[m]=e/np.sqrt(s); m+=1
            tp+=time.perf_counter()-a
        h=[h[1],h[2],u]
    return time.perf_counter()-t0,its,tp,h[2]
def mul(p,v,Ae,zero,n):
    e=np.zeros_like(p.d); e[I]=v.reshape(n,n,n); residual(p.d,p.x,p.y,p.z,zero,e,Ae); return -Ae[I].ravel()
def smooth(p,steps):
    a=p.amplitude(steps); return lambda t: sum(c*l for c,l in zip(a[t],p.loads))
def moving(p,steps,seed):
    """A heat source of fixed size that travels through the material along a bent path."""
    n=p.d.shape[0]-2; rng=np.random.default_rng(seed); g=np.zeros_like(p.d); ax=(np.arange(n)+.5)/n; c=rng.uniform(.3,.7,3); r=rng.uniform(.1,.25,3); ph=rng.uniform(0,6.3,3); w=rng.uniform(1,3,3); size=np.abs(p.loads).max()
    def f(t):
        q=c+r*np.sin(2*np.pi*w*t/100+ph); e=[np.exp(-((ax-v)/.06)**2) for v in q]; out=np.zeros_like(p.d); out[I]=size*np.einsum('i,j,k->ijk',*e); return out
    return f
if __name__=='__main__':
    warm=make('train',0,64); dw=box_setup(warm.d,warm.x,warm.y,warm.z,**W); run(warm,dw,1,True,4,smooth(warm,4)); run(warm,dw,2,False,3,smooth(warm,3))
    mode=sys.argv[1]
    for num in map(int,sys.argv[2:]):
        p=make('train',num,64); data=box_setup(p.d,p.x,p.y,p.z,**W); S=100; L=smooth(p,S) if mode=='smooth' else moving(p,S,num)
        o=dict(num=num,pattern=p.pattern)
        for name,sw,pr in [('base',1,False),('project',1,True)]+([('sweeps2',2,False)] if num<5005 else []):
            T,its,tp,u=run(p,data,sw,pr,S,L); o[name]=dict(s=round(T,2),its=sum(its),late=float(np.mean(its[50:])),overhead=round(tp,2))
            if name=='base': ref=u
            else: o[name]['diff']=float(np.abs(u-ref).max()/np.abs(ref).max())
        print(json.dumps(o),flush=True)
