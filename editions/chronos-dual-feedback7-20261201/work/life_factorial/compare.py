"""Paired calibrated deployment and a two-risk-matched, descriptive policy frontier."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

HERE=Path(__file__).resolve().parent
PREP=HERE/'prepared'
HEAD=HERE/'heads'
POL=HERE/'policies'
ARMS=('G','E','L','EL')
COHORTS=('R16','M8')
GRID=np.arange(101)/50.
RISK=.01
CAP=.02
K=40


def load(b,split,p,co):
    with np.load(PREP/f'{b}-{split}-{p:02d}-{co}.npz') as z:
        return {k:z[k] for k in ('g','e','l','t','prefix','scored','life','complete')}


def train(b):
    groups=[load(b,'dev',0,co) for co in COHORTS]
    pooled={k:np.concatenate([a[k][a['scored']] for a in groups]) for k in groups[0]}
    _,ix=np.unique(pooled['prefix'],return_index=True)
    ix=np.sort(ix)
    assert len(ix)==216
    return {k:v[ix] for k,v in pooled.items()}


def distances(train_x, query, block=False):
    scale=np.maximum(train_x.std(0),.1)
    return cdist(query/scale,train_x/scale,'sqeuclidean')/(train_x.shape[1] if block else 1)


def base_quantile(dist,y):
    # Preserve the published 40-neighbour geometry baseline, while ensuring
    # a sparse qualified donor pool cannot collapse into a single constant.
    k=min(K,max(1,len(y)//2))
    nearest=np.argsort(dist,axis=1,kind='stable')[:,:k]
    return np.quantile(y[nearest],.1,axis=1,method='inverted_cdf')


def predict(tr,w):
    dg=distances(tr['g'],w['g'])
    outputs={'G':base_quantile(dg,tr['life'])}
    coverage={}
    for arm,blocks in [('E',('e',)),('L',('l',)),('EL',('e','l'))]:
        supported=np.ones(len(w['g']),bool)
        valid=np.ones(len(tr['g']),bool)
        for key in blocks:
            supported &= w[key][:,0]>0
            valid &= tr[key][:,0]>0
        if arm=='EL':
            other=np.where(w['e'][:,0]>0,outputs['E'],outputs['L'])
        else:
            other=outputs['G']
        out=other.copy()
        if supported.any() and valid.any():
            d=dg[np.ix_(supported,valid)].copy()
            for key in blocks:
                d+=distances(tr[key][valid,1:],w[key][supported,1:],block=True)
            q=base_quantile(d,tr['life'][valid])
            weight=min(1.,valid.sum()/K)
            out[supported]=weight*q+(1-weight)*other[supported]
        outputs[arm]=out
        coverage[arm]=[int(valid.sum()),int(supported.sum())]
    assert np.array_equal(outputs['G'][w['l'][:,0]==0],outputs['L'][w['l'][:,0]==0])
    return outputs,coverage


def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def metrics(q,truth,mask):
    hold=np.minimum(10,np.floor(GRID[:,None]*q[mask][None,:]*50+1.e-10)/50.)
    diff=hold-truth[mask]
    return np.stack([(diff>1.e-9).mean(1),np.maximum(diff,0).mean(1),np.maximum(-diff,0).mean(1),hold.mean(1)],axis=1)


def solve(obj,prob,target=None):
    n=len(GRID)
    eq=[np.ones(n),prob[:,0]]
    rhs=[1.,RISK]
    if target is not None:
        eq.append(prob[:,1])
        rhs.append(target)
    res=linprog(obj,A_eq=eq,b_eq=rhs,bounds=(0,None),method='highs')
    if not res.success:
        raise RuntimeError(res.message)
    w=np.maximum(0.,res.x)
    return w/w.sum()


def main():
    HEAD.mkdir(exist_ok=True)
    POL.mkdir(exist_ok=True)
    summary,worlds,coverage=[],[],[]
    for b in ('raw','tuned'):
        tr=train(b)
        for co in COHORTS:
            cal={}
            tests={}
            for s,ps in [('cal',[0]),('confirm',range(24,28))]:
                for p in ps:
                    w=load(b,s,p,co)
                    qs,support=predict(tr,w)
                    np.savez_compressed(HEAD/f'{b}-{s}-{p:02d}-{co}.npz',**qs)
                    coverage.append(dict(b=b,co=co,split=s,pair=p,total=len(w['g']),
                                         scored=int(w['scored'].sum()),complete=int(w['complete'].sum()),
                                         ext=int((w['e'][:,0]>0).sum()),local=int((w['l'][:,0]>0).sum()),
                                         scored_ext=int((w['e'][w['scored'],0]>0).sum()),
                                         scored_local=int((w['l'][w['scored'],0]>0).sum()),
                                         **{k+'_training_windows':v[0] for k,v in support.items()}))
                    for arm,q in qs.items():
                        mm=[metrics(q,w['life'],w[mask]) for mask in ('complete','scored')]
                        if s=='cal':
                            cal[arm]=mm[0]
                        else:
                            tests[p,arm]=mm
            obs={a:np.mean([tests[p,a][0] for p in range(24,28)],axis=0) for a in ARMS}
            plans={'frozen':{},'matched':{}}
            for a in ARMS:
                panel=cal[a]
                valid=np.flatnonzero((panel[:,0]<=RISK+1e-12)&(panel[:,1]<=CAP+1e-12))
                best=valid[np.argmin(panel[valid,2])]
                plans['frozen'][a]=np.eye(len(GRID))[best]
            mins=[solve(m[:,1],m)@m[:,1] for m in obs.values()]
            maxs=[solve(-m[:,1],m)@m[:,1] for m in obs.values()]
            target=max(mins)
            if target>min(CAP,min(maxs))+1.e-10:
                raise ValueError(f'No common risk interval {b} {co}: {mins} {maxs}')
            for a,m in obs.items():
                weights=solve(m[:,2],m,target)
                assert abs(weights@m[:,0]-RISK)<1e-8 and abs(weights@m[:,1]-target)<1e-8
                plans['matched'][a]=weights
            recipes={}
            for scenario,choices in plans.items():
                recipes[scenario]={}
                for arm,mix in choices.items():
                    recipes[scenario][arm]=[[float(f),float(v)] for f,v in zip(GRID,mix) if v>1.e-10]
                    for index,panel_name in enumerate(('all_complete','registered')):
                        per_seed=np.stack([mix@tests[p,arm][index] for p in range(24,28)])
                        geo=np.stack([choices['G']@tests[p,'G'][index] for p in range(24,28)])
                        for p,entry,ref in zip(range(24,28),per_seed,geo):
                            worlds.append(dict(b=b,co=co,pair=p,scenario=scenario,arm=arm,panel=panel_name,
                                               over_pct=100*entry[0],over_s=entry[1],miss_s=entry[2],issued_s=entry[3],
                                               saved_s=ref[2]-entry[2]))
                        rate,overs,miss,issued=per_seed.mean(0)
                        saved=geo[:,2]-per_seed[:,2]
                        summary.append(dict(b=b,co=co,scenario=scenario,arm=arm,panel=panel_name,over_pct=100*rate,
                                            over_s=overs,miss_s=miss,issued_s=issued,saved_s=saved.mean(),
                                            saved_pct=100*saved.mean()/geo[:,2].mean(),seeds_better=int(sum(saved>1e-9)),
                                            min_saved=saved.min(),max_saved=saved.max()))
            tmp=POL/f'{b}-{co}.tmp'
            tmp.write_text(json.dumps(recipes,indent=2))
            os.replace(tmp,POL/f'{b}-{co}.json')
            print('ready',b,co,'common mean overrun seconds',target,flush=True)
    write(HERE/'summary.csv',summary)
    write(HERE/'worlds.csv',worlds)
    write(HERE/'support.csv',coverage)


if __name__=='__main__':
    main()
