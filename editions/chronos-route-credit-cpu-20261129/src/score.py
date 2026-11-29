from settings import *
from signals import *
from panels import unpack
from heads import s0,decision,issue,reweight
from progress import update
from legacy_panel import Baselines
from scipy.special import softmax,logit,expit
import csv,io,pickle,gzip,time
import numpy as np

def scores(tag,heads,formal=False):
    data=unpack(tag);rows=data['rows']
    from controls import variants
    from collections import defaultdict
    previous={};lap_starts=[{} for _ in range(16)]
    folder=ROOT/'prefixes'/tag
    paid=pickle.loads((folder/'paid.pkl').read_bytes());labels=pickle.loads((folder/'evaluation.pkl').read_bytes())
    s0s=s0(heads['model'],np.stack([r['f'] for r in rows]))
    base=Baselines();traces=[];summary=io.StringIO()
    writer=csv.writer(summary)
    writer.writerow(['uid','n','t','age','h','stratum','group','natural','center','width','true_life','arm','hold','U','O','J','usable','lap'])
    after={}
    grid=np.array([.5,1,2,3,5,8,10])
    future=[None]*len(rows)
    for i in range(len(rows)-1,-1,-1):
        uid,o,*_=paid[i];future[i]=after.get(uid,float('inf'));after[uid]=o.t
    for i,(row,obs,y,native) in enumerate(zip(rows,paid,labels,s0s,strict=True)):
        uid,o,key,c,width=obs
        assert row['center']==signature(c) and row['width']==signature(width) and key==row['key']
        lap_starts[uid].setdefault(row['lap'],row['t'])
        valid=y is not None and row['n'] in (1,2,3,4,6,8,12,24,40)
        holds=base.arrive(uid,o,c,width,valid)
        if not valid:continue
        actual,strata,group=y
        trace=dict(uid=uid,key=key,t=o.t,life=actual,s0=native,arms={})
        for side in ('space','time'):
            pre='' if side=='space' else 'T-'
            arms=('A','AW','E','EP','EW','EPW') if side=='space' else ('E','EP','EW','EPW')
            cfg=heads['side'][side]
            v=row[side]
            for arm in arms:
                res=decision(row,native,side,arm,cfg['params'],cfg['beta'],cfg['gate'],cfg['threshold'])
                holds[pre+arm]=res['hold'];trace['arms'][pre+arm]={k:v for k,v in res.items() if k!='gate_features'}
            if side=='time':continue
            assert holds['AW']<=holds['A'] and holds['EW']<=holds['E'] and holds['EPW']<=holds['EP']
            res=trace['arms']['EPW'];prior=res['prior'];post=res['posterior']
            lives=v['lives'];curve=np.interp(PROBES,HOLDS,native)
            if len(lives):
                for name,w in [('均匀',np.r_[.5,np.full(len(lives),.5/len(lives))]),('距离',np.r_[.5,.5*softmax(v['x'][:,0])]),('π单独',np.r_[prior[0],(1-prior[0])*post[1:]/post[1:].sum()]),('α单独',np.r_[post[0],(1-post[0])*prior[1:]/prior[1:].sum()])]:
                    holds[name]=issue(curve,lives,w)
            else:
                for name in ('均匀','距离','π单独','α单独'):holds[name]=holds['A']
            holds['告警-永不']=res['pre'];holds['告警-全部']=res['proposal']
            holds['告警-规则']=res['proposal'] if v['support']>=2 else res['pre']
            for lam in (3.,18.):
                for arm in ('E','EP','EW','EPW'):
                    holds[f'{arm}-λ{lam:g}']=decision(row,native,side,arm,cfg['params'],cfg['beta'],cfg['gate'],cfg['threshold'],lam)['hold']
        alternatives,negative=variants(row,native,heads['side']['space'],data['paid_endpoint_evidence'][uid]['space'],previous,lap_starts[uid]);holds.update(alternatives)
        from auxiliary import fusion_holds
        holds.update(fusion_holds(row,native))
        trace['negative_control_support']=negative
        for age in grid:
            for h in (0,2):
                if age+h>10:continue
                label=strata.get((age,h),'regression')
                l=max(actual-age,0.)
                for arm,d in holds.items():
                    admitted=max(d-age,0.);U=max(0,l-admitted);O=max(0,admitted-l)
                    writer.writerow([uid,row['n'],o.t,age,h,label,group,int(future[i]>o.t+age),row['center'],row['width'],actual,arm,d,U,O,U+9*O,min(l,admitted),row['lap']])
        traces.append(trace)
    dst=ROOT/'scores'/tag
    write(dst/'scores.csv.gz',gzip.compress(summary.getvalue().encode(),compresslevel=2,mtime=0))
    write(dst/'decisions.pkl.gz',gzip.compress(pickle.dumps(traces,protocol=5),compresslevel=2,mtime=0))
    put(dst/'receipt.json',dict(prefixes=len(rows),scored=len(traces),data_sha=digest(dst/'scores.csv.gz'),trace_sha=digest(dst/'decisions.pkl.gz'),heads_sha=digest(ROOT/'models/life.pkl')))
    if formal:update('panel-'+tag.removeprefix('confirm-'),'completed','逐前缀同中心/宽度与分龄评分',dst/'receipt.json')
