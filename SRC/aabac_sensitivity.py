"""A-ABAC parameter sensitivity on UNSW-NB15 (HTTA seed 0, band offset delta=0.35): one parameter varied at a time."""
import numpy as np, json, copy
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import config
from aabac import replay, metrics, criticality, DEFAULT
D=np.load(os.path.join(config.DATA,'unsw.npz')); A=np.load(os.path.join(config.DATA,'unsw_aux.npz'),allow_pickle=True)
R=np.load(os.path.join(config.RESULTS,'unsw_ple_s0_pred.npz')); P,te=R['P'].astype(np.float64),R['te']
y=D['y'][te]; src=A['src'][te]; c=criticality(A['dport'][te])
out=[]
grid=[('a_dn',[0.1,0.3,0.6]),('a_up',[0.002,0.01,0.05]),('be',[0.0,0.1,0.2]),('w2',[0.15,0.25,0.35])]
for k,vals in grid:
    for v in vals:
        cfg=copy.deepcopy(DEFAULT)
        if k=='w2':
            w=list(cfg['w']); w[1]=v; s=sum(w); cfg['w']=tuple(x/s for x in w)
        else: cfg[k]=v
        dec,lat=replay(P,src,c,'full',delta=0.35,cfg=cfg); m=metrics(dec,y,src)
        out.append(dict(param=k,value=v,**m)); print(k,v,{q:round(m[q],4) for q in ['ACR','ADR','BFR','BDR']},flush=True)
json.dump(out,open(os.path.join(config.RESULTS,'abac_sens_unsw.json'),'w'),indent=1)
