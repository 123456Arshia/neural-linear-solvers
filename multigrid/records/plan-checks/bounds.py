"""Bounds for each kind of design, training layouts 5000+. Iterations only, so layouts run side by side."""
import sys, json, time, numpy as np, scipy.linalg as sl
from numba import njit
from composite.kernels3 import *
from composite.kernels3 import box_setup, box_apply, first_sweeps, half_sweep, residual, sweep, coarse_residual, restrict, prolong, dot
from composite.problems3 import make, INNER
W=dict(cycles=2,twice_from=2); TOL=1e-8

@njit
def coarse(levels, inverse, k, cyc, tf, reps):
    """solve grid k with reps symmetric cycles (recursive through a loop at grid 1 only)"""
    pass

def product(p,v):
    r=np.zeros_like(v); residual(p.d,p.x,p.y,p.z,np.zeros_like(v),v,r); return -r

def grid1_solver(data, reps):
    levels,inv,cyc,tf=data; last=len(levels)-1
    def cycle(k,visit_from):
        if k==last:
            m=levels[k][7].shape[0]-2
            levels[k][8][1:-1,1:-1,1:-1]=(inv@levels[k][7][1:-1,1:-1,1:-1].ravel()).reshape(m,m,m); return
        d,x,y,z,C,w,Wt,f,u,rest=levels[k]
        for _ in range(cyc if k>=visit_from else 1):
            sweep(C,w,f,u,False); coarse_residual(C,f,u,rest)
            restrict(Wt,rest,levels[k+1][7]); levels[k+1][8][:]=0.; cycle(k+1,visit_from)
            prolong(Wt,levels[k+1][8],u); sweep(C,w,f,u,True)
    def solve():
        for _ in range(reps): cycle(1,2)
    return solve

def precond(data, sweeps=1, reps=None):
    if sweeps==1 and reps is None:
        def ap(r):
            out=np.zeros_like(r); box_apply(data,r,out); return out
        return ap
    levels=data[0]; solve=grid1_solver(data, reps or 1)
    def ap(r):
        d,x,y,z,C,w,Wt,f,u,rest=levels[0]; f[:]=r
        first_sweeps(d,x,y,z,w,f,u)
        for _ in range(sweeps-1): half_sweep(d,x,y,z,w,f,u,0); half_sweep(d,x,y,z,w,f,u,1)
        residual(d,x,y,z,f,u,rest); restrict(Wt,rest,levels[1][7]); levels[1][8][:]=0.; solve()
        prolong(Wt,levels[1][8],u)
        for _ in range(sweeps): half_sweep(d,x,y,z,w,f,u,1); half_sweep(d,x,y,z,w,f,u,0)
        return u.copy()
    return ap

def cg(p, f, u, M, V=None, AV=None):
    I=INNER; whole=np.linalg.norm(f[I]); r=np.zeros_like(f); residual(p.d,p.x,p.y,p.z,f,u,r)
    if V is not None:
        c=V.T@r[I].ravel(); u=u.copy(); u[I]+=(V@c).reshape(u[I].shape); residual(p.d,p.x,p.y,p.z,f,u,r)
    k=0; q=np.zeros_like(f); P=None
    while np.linalg.norm(r[I])>TOL*whole and k<300:
        h=M(r)
        if V is not None: h[I]-=(V@(AV.T@h[I].ravel())).reshape(h[I].shape)
        rz=(r[I]*h[I]).sum(); P=h if P is None else h+rz/old*P; q=product(p,P); a=rz/(P[I]*q[I]).sum(); u=u+a*P; r=r-a*q; old=rz; k+=1
    return k,u

def modes(p,M,m=70,keep=32,seed=0):
    I=INNER; n=p.d.shape[0]-2; Q=np.zeros((n**3,m)); AQ=np.zeros((n**3,m)); v=np.zeros_like(p.d); v[I]=np.random.default_rng(seed).standard_normal((n,n,n))
    v=M(product(p,v)); T=np.zeros((m,m))
    for j in range(m):
        x=v[I].ravel()
        for _ in range(2): x=x-Q[:,:j]@(AQ[:,:j].T@x)
        g=np.zeros_like(p.d); g[I]=x.reshape(n,n,n); ag=product(p,g); s=np.sqrt((g[I]*ag[I]).sum()); g/=s; ag/=s
        Q[:,j]=g[I].ravel(); AQ[:,j]=ag[I].ravel(); v=M(ag); T[:j+1,j]=AQ[:,:j+1].T@v[I].ravel()
    T=np.triu(T)+np.triu(T,1).T; w,S=np.linalg.eigh(T); return w,Q@S[:,:keep],AQ@S[:,:keep]

def one(number):
    p=make('train',number,64); data=box_setup(p.d,p.x,p.y,p.z,**W); base=precond(data); S=30
    out=dict(number=number,pattern=p.pattern,loads=len(p.loads),contrast=float(np.log10(p.contrast)),dt=float(np.log10(p.dt)))
    amp=p.amplitude(S); I=INNER; hist=[p.start.copy()]; fs=[]; its=[]
    for t in range(S):
        f=hist[-1]+sum(a*l for a,l in zip(amp[t],p.loads)); fs.append(f)
        u=3*(hist[-1]-hist[-2])+hist[-3] if t>=2 else hist[-1].copy()
        k,u=cg(p,f,u,base); its.append(k); hist.append(u)
    out['base_all']=its; test=[5,12,20,29]; guess=lambda t:3*(hist[t]-hist[t-1])+hist[t-2]
    out['base']=np.mean([its[t] for t in test])
    # projection of the solution on the last m solutions, energy norm
    for m in (4,8,12):
        c=[]
        for t in range(12,S):
            B=np.stack([hist[t-j][I].ravel() for j in range(min(m,t+1))],1); Qb,_=np.linalg.qr(B)
            AQ=np.stack([product(p,np.pad(q.reshape(64,64,64),1))[I].ravel() for q in Qb.T],1)
            y=np.linalg.lstsq(Qb.T@AQ,Qb.T@fs[t][I].ravel(),rcond=1e-13)[0]
            c.append(cg(p,fs[t],np.pad((Qb@y).reshape(64,64,64),1),base)[0])
        out[f'project{m}']=float(np.mean(c))
    out['base_late']=float(np.mean(its[12:]))
    for name,s,r in (('sweeps2',2,None),('coarse_exact',1,6),('sweeps2_coarse_exact',2,6)):
        M=precond(data,s,r); out[name]=float(np.mean([cg(p,fs[t],guess(t),M)[0] for t in test]))
    w,V,AV=modes(p,base); out['eig_low']=w[:6].round(3).tolist(); out['eig_high']=float(w[-1])
    for k in (4,16,32): out[f'deflate{k}']=float(np.mean([cg(p,fs[t],guess(t),base,V[:,:k],AV[:,:k])[0] for t in test]))
    return out
if __name__=='__main__':
    for n in map(int,sys.argv[1:]):
        t=time.time(); print(json.dumps(one(n)|{'s':round(time.time()-t)}),flush=True)
