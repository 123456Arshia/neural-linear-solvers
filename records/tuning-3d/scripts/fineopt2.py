import sys,time,json,numpy as np,torch
sys.path.insert(0,'/tmp')
from composite.solver3 import *; from composite.solver3 import add_spot,coarse_solve,condition
from composite.problems3 import *
from concurrent.futures import ProcessPoolExecutor
n=64; N=n+2
ZERO=slice(1,-1)
def pad(u): return torch.nn.functional.pad(u,(1,1,1,1,1,1))
class Fine:
    def __init__(s,p):
        c=lambda v: torch.from_numpy(v[INNER].astype(np.float32)); s.d,s.x,s.y,s.z=map(c,(p.d,p.x,p.y,p.z))
        c=lambda v: torch.from_numpy(v[INNER].copy()); s.D=[c(v) for v in (p.d,p.x,p.y,p.z)]
        i=torch.arange(n); s.red=((i[:,None,None]+i[:,None]+i)%2==0)  # first colour: k = 1 + (i+j)%2 in 1-based => i+j+k odd (1-based) => even (0-based)
    def A(s,u,f64=False):
        d,x,y,z=s.D if f64 else (s.d,s.x,s.y,s.z); r=d*u
        X=x[:,:,:-1]; Y=y[:,:-1]; Z=z[:-1]; q=torch.nn.functional.pad
        r=r-q(X*u[:,:,1:],(0,1))-q(X*u[:,:,:-1],(1,0))-q(Y*u[:,1:],(0,0,0,1))-q(Y*u[:,:-1],(0,0,1,0))-q(Z*u[1:],(0,0,0,0,0,1))-q(Z*u[:-1],(0,0,0,0,1,0))
        return r
class Coarse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,W,r,solver):
        u,rest,ys=solver(r); ctx.s=solver; ctx.rest,ctx.ys=rest,ys; return u
    @staticmethod
    def backward(ctx,g):
        z,restz,ysz=ctx.s(g)
        gW=restz[...,None]*ctx.ys+ctx.rest[...,None]*ysz if ctx.needs_input_grad[0] else None
        return gW,z,None
class Solver:
    """u = P C^-1 P' r with a nearly exact solve"""
    def __init__(s,p,fine,W,inner):
        def ch(k,mat,mass,loss,Wk):
            if k==0 and W is not None: Wk[INNER]=W
            return np.ones_like(mass)[INNER]
        s.data=Setup(p,Options(follow=.02,inner=inner),choose=ch).data; s.fine=fine; s.W=s.data[0][0][6]
        s.inner=inner
    def __call__(s,r):
        lev=s.data[0]; R=np.zeros((N,)*3,np.float32); R[INNER]=r.detach().numpy(); restrict(s.W,R,lev[1][7])
        d=s.data; coarse_solve(lev,d[1],d[2],d[3],d[5],d[6],d[7],d[8],d[9]); y=lev[1][8]; u=np.zeros_like(R); prolong(s.W,y,u)
        ut=torch.from_numpy(u[INNER].copy()); rest=r-s.fine.A(ut)
        Y=torch.from_numpy(y[1:,1:,1:].copy())  # nodes 1..33
        c=torch.arange(n)//2; ys=torch.stack([Y[c+(q>>2)][:,c+(q>>1&1)][:,:,c+(q&1)] for q in range(8)],-1)
        return ut,rest,ys
def M(fine,w,W,solver,r):
    """w: list of relaxation fields (already divided by d) for each pass"""
    red=fine.red; f=r.float(); u=w[0]*f*red
    u=u+torch.where(red,0.,w[0]*(f-fine.A(u)))
    for v in w[1:]:
        u=u+torch.where(red,v*(f-fine.A(u)),0.); u=u+torch.where(red,0.,v*(f-fine.A(u)))
    u=u+Coarse.apply(W,f-fine.A(u),solver)
    for v in w[::-1]:
        u=u+torch.where(red,0.,v*(f-fine.A(u))); u=u+torch.where(red,v*(f-fine.A(u)),0.)
    return u.double()
def cg(fine,w,W,solver,r,nb,steps):
    out=[torch.log10(r.norm()/nb)]; p=None; rz=None
    for _ in range(steps):
        h=M(fine,w,W,solver,r); old,rz=rz,(r*h).sum(); p=h if p is None else h+rz/old*p; q=fine.A(p,True); a=rz/(p*q).sum(); r=r-a*q; out.append(torch.log10(r.norm()/nb))
    return torch.stack(out)
def crossing(l,tol=-8.):
    l=l.detach().numpy()
    for k in range(1,len(l)):
        if l[k]<tol: return k-1+(l[k-1]-tol)/(l[k-1]-l[k])
    return len(l)-1+(l[-1]-tol)/max(l[-2]-l[-1],1e-3)
def samples(p,s,steps):
    """starting residuals of real time steps"""
    S=Setup(p,Options(follow=.02)); past=[p.start.copy() for _ in range(3)]; F=(p.d,p.x,p.y,p.z); out=[]; sh=p.d.shape
    for t in range(steps):
        b=past[2]+p.loads[0]; add_spot(s[t],b); x0=3*(past[2]-past[1])+past[0] if t>1 else 2*past[2]-past[1]; r,h=np.zeros(sh),np.zeros(sh); residual(*F,b,x0,r); nb=np.sqrt(dot(b,b)); out.append((torch.from_numpy(r[INNER].copy()),float(nb)))
        first=True; pp,q=np.zeros(sh),np.zeros(sh); rz=0
        while np.sqrt(dot(r,r))>1e-8*nb: condition(S.data,r,h); old,rz=rz,dot(r,h); al=rz/advance(*F,h,0. if first else rz/old,pp,q); first=False; update(al,pp,q,x0,r)
        past=[past[1],past[2],x0]
    return out
def job(a):
    num,fam,what,grad_steps,passes=a; torch.set_num_threads(1); torch.manual_seed(0); t0=time.time()
    p=make('train',num,family=fam); s=moving_spot('train',num,12); fine=Fine(p); data=samples(p,s,12)
    S=Solver(p,fine,None,6); W0=torch.from_numpy(S.data[0][0][6][INNER].astype(np.float32)); base=[torch.ones(n,n,n)/fine.d]*passes
    # check against the fast code
    r=np.zeros((N,)*3); r[INNER]=data[3][0].numpy(); h=np.zeros_like(r); d=list(S.data); d[4]=passes; condition(tuple(d),r,h); e=float((M(fine,base,W0,S,data[3][0])-torch.from_numpy(h[INNER])).norm()/np.linalg.norm(h)) 
    def score(w,W,S):
        with torch.no_grad(): return [crossing(cg(fine,w,W,S,r,nb,7)) for r,nb in data]
    first=score(base,W0,S); k0=max(3,int(np.floor(np.mean(first))))
    few=torch.zeros(passes,2,requires_grad=True); raw=[torch.zeros(n,n,n,requires_grad=True) for _ in range(passes)]; aw=torch.zeros(n,n,n,8,requires_grad=True)
    def params():
        # relaxation in (0,2) with 1 at raw=0
        w=[2*torch.sigmoid(2*v)/fine.d for v in raw] if 'w' in what else base
        if 'c' in what: w=[2*torch.sigmoid(2*torch.where(fine.red,few[i,0],few[i,1]))/fine.d for i in range(passes)]
        if 'W' not in what: return w,W0,None
        V=W0*torch.exp(aw); V=V*(W0.sum(-1,keepdim=True)/V.sum(-1,keepdim=True).clamp_min(1e-30)); return w,V,V
    groups=[*([few] if 'c' in what else []),*(raw if 'w' in what else []),*([aw] if 'W' in what else [])]; opt=torch.optim.Adam(groups,lr=.05); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,grad_steps); hist=[]
    for g in range(grad_steps):
        w,W,V=params(); So=Solver(p,fine,W.detach().numpy(),6) if V is not None else S
        r,nb=data[int(torch.randint(0,10,()))]  # steps 0..9; 10 and 11 are never seen
        l=cg(fine,w,W,So,r,nb,k0); loss=(l[2:]-l[0]).mean(); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); hist.append(float(loss))
    w,W,V=params(); So=Solver(p,fine,W.detach().numpy(),6) if V is not None else S; last=score(w,W,So)
    R=dict(constants=(2*torch.sigmoid(2*few)).detach().flatten().tolist(),num=num,fam=fam,what=what,passes=passes,check=e,before=first,after=last,seen=(np.mean(first[:10]),np.mean(last[:10])),new=(np.mean(first[10:]),np.mean(last[10:])),minutes=(time.time()-t0)/60)
    torch.save(dict(w=[v.detach()*fine.d for v in w],W=W.detach()),f'/tmp/t3/opt-{fam}-{num}-{what}-{passes}.pt'); print(json.dumps({k:(v if not isinstance(v,(list,tuple)) else np.round(v,2).tolist()) for k,v in R.items()}),flush=True); return R
if __name__=='__main__':
    if sys.argv[1]=='test': job((6001,'fibres','wW',4,2))
    else:
        todo=[(k,f,w,int(sys.argv[2]),2) for w in sys.argv[3].split(',') for f in ('fibres','mixed') for k in (6000,6001,6002,6004)[:int(sys.argv[4])]]
        with ProcessPoolExecutor(4) as pool: list(pool.map(job,todo))
