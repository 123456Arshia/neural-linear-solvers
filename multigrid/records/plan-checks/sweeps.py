import sys;sys.path.insert(0,'/tmp/plan')
from timed import *
for num in map(int,sys.argv[1:]):
    p=make('train',num,64);data=box_setup(p.d,p.x,p.y,p.z,**W);o={}
    for name,L in (('smooth',smooth(p,25)),('moving',moving(p,25,num))):
        o[name]=[round(float(np.mean(run(p,data,s,False,25,L)[1][8:])),1) for s in (1,2,3,4)]
    print(p.pattern,o,flush=True)
