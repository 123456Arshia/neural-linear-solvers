# steps with a fraction, at different times of a simulation, standard and design 2. Training layouts only.
import numpy as np,torch
from concurrent.futures import ProcessPoolExecutor
from composite.compare3 import load,METHODS
from composite.designer3 import design
from composite.gradient3 import Gradient
from composite.problems3 import make,moving_spot
from composite.rollout3 import *
from composite.solver3 import Options,Setup
KEEP=(0,1,3,6,10,20,30,45,60,75,90,99)
def job(num):
    torch.set_num_threads(1); p=make('train',num); o=METHODS['standard']; data=starts(p,Setup(p,o),moving_spot('train',num,100),100,KEEP); A=Matrix(p); out=[]
    for net in (None,load('/tmp/runs/two-0-b/best.pt')):
        from composite.designer3 import Designer
        kw=design(net if net else Designer(width=0,coarse_width=0)); run=Gradient(p,kw['passes'],kw['choose']); v=[]
        with torch.no_grad():
            for d in data: v.append(crossing(fall(run,A,d,max(3,d[2]+4)))); run.tape.clear()
        out.append(v)
    return num,p.pattern,out,[float(np.log10(d[0].std()/1e-30)-0) for d in data]
if __name__=='__main__':
    R=[]
    with ProcessPoolExecutor(4) as pool:
        for num,pat,o,_ in pool.map(job,range(20100,20124)): R.append(o)
    R=np.array(R); print('step   ',KEEP); print('std    ',R[:,0].mean(0).round(2)); print('net    ',R[:,1].mean(0).round(2)); print('ratio  ',np.exp(np.log(R[:,1]/R[:,0]).mean(0)).round(3)); print('worse on',(R[:,1]>R[:,0]).sum(0))
