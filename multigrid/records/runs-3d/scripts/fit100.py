# whole CG steps over 100 time steps: standard, numbers fitted to this layout (on steps up to 24), design 2, and the two trials
import numpy as np,torch
from concurrent.futures import ProcessPoolExecutor
from composite.compare3 import load,METHODS
from composite.designer3 import design
from composite.problems3 import make,moving_spot
from composite.solver3 import *
INNER=np.s_[1:-1,1:-1,1:-1]
def job(num):
    torch.set_num_threads(1); p=make('train',num); s=moving_spot('train',num,100); F=torch.load(f'/tmp/t3/joint-mixed-{num}-2-fc.pt',weights_only=False)
    size=lambda v:(2*torch.sigmoid(2*v)).numpy()
    def ch(k,mat,mass,loss,Wk):
        if k>3: return np.ones_like(mass)[INNER]
        W0=Wk[INNER].copy(); V=W0*np.exp(F['grow'][k].numpy()); V*=np.abs(W0).sum(-1,keepdims=True)/np.maximum(np.abs(V).sum(-1,keepdims=True),1e-30); Wk[INNER]=V
        return size(F['rel'][k]) if k else np.ones_like(mass)[INNER]
    out=[simulate(p,Setup(p,METHODS['standard']),s,100).counts, simulate(p,Setup(p,Options(),choose=ch,passes=lambda:[size(v) for v in F['raw']]),s,100).counts]
    with torch.no_grad():
        for n in ('two-0-b/last','trial-early/last','trial-late/last'):
            q=f'/tmp/runs/{n}.pt'; 
            if 'trial' in n or True: q=q.replace('last','best') if n.startswith('two') else q
            saved=torch.load(q,weights_only=False)
            if 'settings' not in saved: continue
            out.append(simulate(p,Setup(p,Options(),**design(load(q))),s,100).counts)
    return num,p.pattern,np.array(out)
if __name__=='__main__':
    R=[]
    with ProcessPoolExecutor(4) as pool:
        for num,pat,c in pool.map(job,range(6000,6010)): R.append(c); print(num,pat,c.sum(1),flush=True)
    R=np.array(R); g=lambda a:np.exp(np.log(a[:,1:].sum(2)/a[:,:1].sum(2)).mean(0)).round(3)
    print('ratios (fitted, design 2, trials): all',g(R),'first 30',g(R[:,:,:30]),'last 70',g(R[:,:,30:])); m=np.median(R.sum(2),0); print('ratio of medians',(m[1:]/m[0]).round(3))
