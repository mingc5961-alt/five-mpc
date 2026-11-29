"""Shared-panel diagnostic variants with support-preserving, prefix-causal substitutions."""
from settings import *
from signals import *
from heads import decision,prior,issue,utility
from collections import defaultdict
from scipy.special import softmax,expit
import numpy as np

def variants(row,native,cfg,old_records,previous,lap_starts):
    key=row['key'];side='space';orig=row[side];p=orig['packet']
    pool=[r for r in old_records if r['end']<p.start and r['issued']<p.start]
    curve=np.interp(PROBES,HOLDS,native)
    def evaluate(v,arm='EPW'):
        obj={**row,side:v}
        return decision(obj,native,side,arm,cfg['params'],cfg['beta'],cfg['gate'],cfg['threshold'])
    def signal(olds,**kwargs):
        s,c,sup=evidence(p,olds,**kwargs)
        return {**orig,'credit':s,'cap':c,'support':sup}
    out={}
    for name,config in [('去预测形状',dict(use_shape=False)),('去年龄核',dict(use_age=False)),('去收缩',dict(kappa=0.)),('至少一圈',dict(min_laps=1)),('至少两圈',dict(min_laps=2)),('局部近邻',dict(local=True,min_laps=1))]:
        out[name]=evaluate(signal(pool,**config))['hold']
    even=signal([r for r in pool if r['lap']%2==0],min_laps=1)
    odd=signal([r for r in pool if r['lap']%2],min_laps=1)
    out['独立圈证据池']=evaluate({**even,'cap':odd['cap']})['hold']
    out['过圈清空']=evaluate(signal([r for r in pool if r['lap']==p.lap]))['hold']
    z=orig['z'].copy();z[3:6]=0
    # Restrict the changed fields to the acceptance gate. Keep the identical proposal.
    main=evaluate(orig);features=main['gate_features'].copy()
    features[len(row['f'])+3:len(row['f'])+6]=0
    gate=cfg['gate']
    choice=gate is not None and main['proposal']<main['pre'] and gate.predict_proba(features[None])[0,1]>=cfg['threshold']
    out['告警去风险分歧']=main['proposal'] if choice else main['pre']
    # Compare directed visit correspondence with elapsed time since the most recent observed anchor.
    eligible=[]
    for r in pool:
        a=r['lap'];b=p.lap
        if a>=b or a not in lap_starts or b not in lap_starts:continue
        if abs((r['issued']-lap_starts[a])-(p.t-lap_starts[b]))<=2:
            eligible.append(r)
    out['旧圈钟表']=evaluate(signal(eligible,temporal=True,min_laps=1))['hold']
    # Preserve kinematic/noise and candidate-count strata across legal earlier packets.
    bucket=(row['uid'],len(orig['lives']),min(3,int(np.linalg.norm(p.center[5]-p.center[0])/6)),min(3,int(np.log1p(np.sum(p.width)))),
        orig['support']>0, bool(np.any(orig['credit'])),orig['cap']<10)
    donors=[v for v in previous.get(bucket,[]) if v['t']<p.start]
    donor=donors[int(key[:8],16)%len(donors)]['space'] if donors else None
    n=len(orig['lives'])
    diag=dict(donor_available=bool(donors),permutable_future=bool(donor is not None and n),permutable_credit=bool(donor is not None and np.any(orig['credit'])),permutable_warning=bool(donor is not None and orig['cap']<10))
    if donor is not None and n:
        # Legal old paths are transferred to the current station-relative anchor before scoring.
        dp=donor['packet'];rot=basis(dp.heading).T@basis(p.heading)
        paths=[(v.path-v.path[0])@rot+p.point for v in dp.candidates]
        newlife=np.array([lifespan(p.center,interp(PROBES,GRID,path)) for path in paths])
        x=orig['x'].copy();x[:,2]=newlife/10
        follow={**orig,'lives':newlife,'x':x}
    else:follow=orig
    perm=np.roll(np.arange(n),1) if n else np.array([],int)
    cr=donor['credit'][perm] if donor is not None and n else orig['credit']
    cap=donor['cap'] if donor is not None else orig['cap']
    for name,value in [('错配外库后续',follow),('错配候选信用',{**orig,'credit':cr}),('错配告警',{**orig,'cap':cap}),('联合错配',{**follow,'credit':cr,'cap':cap})]:
        out[name]=evaluate(value)['hold']
    previous.setdefault(bucket,[]).append(row)
    # Fit-free capacity controls use the identical preselected candidates and native curve.
    n=len(orig['lives'])
    if n:
        logits=orig['x']@cfg['params'][:7]
        weights=prior(orig,cfg['params'])
        for name,w in [('单一标量门',np.r_[.5,.5*np.ones(n)/n]),('仅候选自适应',np.r_[.5,.5*softmax(logits)]),
                       ('联合K+1归一化',softmax(np.r_[0.,logits+np.r_[1.,orig['z']]@cfg['params'][7:]]))]:
            out[name]=issue(curve,orig['lives'],w)
    else:
        for name in ('单一标量门','仅候选自适应','联合K+1归一化'):out[name]=issue(curve,[],np.ones(1))
    return out,diag
