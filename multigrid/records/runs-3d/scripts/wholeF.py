import sys,time,json,numpy as np,torch
from composite.rollout3 import *; from composite.gradient3 import Gradient; from composite.solver3 import *; from composite.problems3 import *
from concurrent.futures import ProcessPoolExecutor
BAR=0.02 if len(sys.argv)>5 else 0.
SW=(0.8,1.15,1.3,0.9); lg=lambda s: np.log(s/(2-s))/2
ALL=[0,1,3,5,8,10,14,18,23,27,32,37,42,48,54,60,66,72,79,86,93,99]
def job(a):
    num,fam,tw,grad_steps,what=a; torch.set_num_threads(1); torch.manual_seed(0); t0=time.time(); n=64
    p=make('train',num,family=fam); s=moving_spot('train',num,100); o=Options(swing=SW,twice_from=tw,follow=BAR); A=Matrix(p)
    data=starts(p,Setup(p,Options(swing=SW,follow=.02)),s,100,ALL); train=list(range(0,len(ALL),2))
    red=torch.from_numpy(np.indices((n,)*3).sum(0)%2==0)
    raw=[torch.where(red,lg(SW[2*i]),lg(SW[2*i+1])).float().requires_grad_() for i in range(2)]; size=lambda v: 2*torch.sigmoid(2*v)
    grow={}; rel={}
    for k in range(4):
        m=n>>k; grow[k]=torch.zeros(m,m,m,8,requires_grad=True); rel[k]=torch.zeros(m,m,m,requires_grad=True)
    def build():
        P=[size(v) for v in raw]; Wt={}; 
        def ch(k,mat,mass,loss,Wk):
            if 'c' in what or k==0:
                W0=torch.from_numpy(Wk[INNER].astype(np.float32)); V=W0*torch.exp(grow[k]); V=V*(W0.abs().sum(-1,keepdim=True)/V.abs().sum(-1,keepdim=True).clamp_min(1e-30)); Wt[k]=V; Wk[INNER]=V.detach().numpy()
                return size(rel[k]).detach().numpy() if k else np.ones_like(mass)[INNER]
            return np.ones_like(mass)[INNER]
        run=Gradient(p,[v.detach().numpy() for v in P],ch,twice_from=2,bar=BAR); return run,P,Wt
    params=[*raw,grow[0]]+([grow[1],grow[2],grow[3],rel[1],rel[2],rel[3]] if 'c' in what else []); opt=torch.optim.Adam(params,lr=.05); sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,grad_steps)
    def score():
        run,_,_=build(); out=[]
        with torch.no_grad():
            for d in data: out.append(crossing(fall(run,A,d,16))); run.tape.clear()
        return out
    first=score()
    for g in range(grad_steps):
        i=train[int(torch.randint(0,len(train),()))]; run,P,Wt=build(); l=fall(run,A,data[i],max(3,min(8,int(first[i])))); loss=(l[2:]-l[0]).mean(); opt.zero_grad(); loss.backward(); gp,gr,gW=run.finish()
        T=[*P,*[Wt[k] for k in Wt]]; G=[*gp,*[gW[k] for k in Wt]]
        if 'c' in what: T+= [size(rel[k]) for k in (1,2,3)]; G+=[gr[k] for k in (1,2,3)]
        torch.autograd.backward(T,[torch.from_numpy(np.ascontiguousarray(q)).to(t.dtype) for t,q in zip(T,G)]); opt.step(); sch.step()
    last=score(); un=[i for i in range(len(ALL)) if i not in train]
    torch.save(dict(raw=[v.detach() for v in raw],grow={k:v.detach() for k,v in grow.items()},rel={k:v.detach() for k,v in rel.items()}),f'/tmp/t3/wholeF-{fam}-{num}-{tw}-{what}.pt')
    # real solver
    def ch(k,mat,mass,loss,Wk):
        if 'c' in what or k==0:
            W0=Wk[INNER].copy(); V=W0*np.exp(grow[k].detach().numpy()); V*=np.abs(W0).sum(-1,keepdims=True)/np.maximum(np.abs(V).sum(-1,keepdims=True),1e-30); Wk[INNER]=V
            return size(rel[k]).detach().numpy() if k else np.ones_like(mass)[INNER]
        return np.ones_like(mass)[INNER]
    b=simulate(p,Setup(p,o),s,100).counts; c=simulate(p,Setup(p,Options(twice_from=tw,follow=BAR),choose=ch,passes=lambda:[size(v).detach().numpy() for v in raw]),s,100).counts
    R=dict(fam=fam,num=num,tw=tw,what=what,seen=(np.mean([first[i] for i in train]),np.mean([last[i] for i in train])),new=(np.mean([first[i] for i in un]),np.mean([last[i] for i in un])),count=(int(b.sum()),int(c.sum())),first30=(int(b[:30].sum()),int(c[:30].sum())),last70=(int(b[30:].sum()),int(c[30:].sum())),minutes=(time.time()-t0)/60)
    print(json.dumps(R),flush=True); return R
if __name__=='__main__':
    todo=[(k,f,tw,int(sys.argv[1]),w) for w in sys.argv[2].split(',') for f in sys.argv[4].split(',') for k in range(6000,6010) for tw in map(int,sys.argv[3].split(','))]
    with ProcessPoolExecutor(4) as pool: list(pool.map(job,todo))
