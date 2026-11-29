from settings import *
from progress import db,update
import gzip,csv,io
import numpy as np
import pandas as pd

def ci(x,rng):
    x=np.asarray(x,dtype=float);x=x[np.isfinite(x)]
    if not len(x):return dict(n=0,mean=None,lower=None,upper=None)
    q=np.quantile(np.mean(x[rng.integers(0,len(x),(20000,len(x)))],axis=1),[.025,.975])
    return dict(n=len(x),mean=float(x.mean()),lower=float(q[0]),upper=float(q[1]))

def world_frame(tag):
    f=pd.read_csv(ROOT/'scores'/tag/'scores.csv.gz')
    subset=f[(f.stratum=='same_direction_revisit')&f.n.isin([6,8,12,24,40])&f.age.isin([2,3,5])&(f.h==0)]
    v=subset.groupby(['arm','n','age'])[['U','O','J','usable']].mean().groupby('arm').mean().reset_index()
    v['pair']=int(tag.split('-')[1]);v['cohort']=tag.split('-')[2]
    return v

def collect(stage):
    count=48 if stage=='confirm' else 16
    one=pd.concat([world_frame(f'{stage}-{i:02d}-{c}') for i in range(count) for c in ('R16','M8')],ignore_index=True)
    eps=[]
    gl='main-*' if stage=='confirm' else 'dev-*'
    for f in (ROOT/'episodes').glob(gl+'.json'):
        e=read(f)
        if e['split']!=stage or e['scale']!=.75:continue
        r=e['result'];b=np.asarray(r['bits']);events=e['events'];u=np.array([v[0] for v in events]);ts=np.array([v[2] for v in events])/1e6
        eps.append(dict(pair=e['world']-(790000 if stage=='confirm' else 780000),cohort=e['cohort'],arm=e['rule'],seed=e['seed'],G=r['G_mbps'],R=100*r['R'],unavailable=100*r['unavailable_fraction'],mispoint=100*(r['R']-r['unavailable_fraction']),paid_s=r['ledger_s'][0],P5=np.percentile(b/180e6,5),Jain=b.sum()**2/(len(b)*(b@b)),max_gap=max(np.max(np.diff(np.r_[0,ts[u==j],180])) for j in range(16))))
    assert len(eps)==count*2*16
    two=pd.DataFrame(eps).groupby(['pair','cohort','arm'],as_index=False).mean(numeric_only=True)
    return one,two

def report():
    one,two=collect('confirm');dst=ROOT/'report';dst.mkdir(exist_ok=True)
    one.to_csv(dst/'E1-worlds.csv',index=False);two.to_csv(dst/'E2-worlds.csv',index=False)
    rng=np.random.default_rng(20261129)
    diffs=[]
    for frame,methods,measures in [(one,[('EPW','T-EPW'),('E','A'),('EP','E'),('EPW','EW'),('EW','E'),('EPW','EP'),('AW','A')],['U','O','J','usable']),(two,[('VALUE-EPW','VALUE-T-EPW'),('VALUE-EPW','VALUE-EW'),('VALUE-EPW','VALUE-EP'),('VALUE-EPW','AoI-DQN-fixed'),('VALUE-EPW','EDF-EPW')],['G','R'])]:
        for a,b in methods:
            for m in measures:
                mat=frame.pivot(index=['pair','cohort'],columns='arm',values=m)
                if a not in mat or b not in mat:continue
                d=(mat[a]-mat[b]).unstack('cohort')
                for group,x in [('R16',d.R16),('M8',d.M8),('R16-M8',d.R16-d.M8)]:diffs.append(dict(a=a,b=b,metric=m,group=group,**ci(x,rng)))
    pd.DataFrame(diffs).to_csv(dst/'paired-contrasts.csv',index=False)
    tab=two.groupby(['cohort','arm'])[['G','R','unavailable','mispoint','paid_s','P5','Jain','max_gap']].mean()
    tab.to_csv(dst/'E2-14-methods.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    for ax,(group,data) in zip(axes,one.groupby('cohort')):
        for arm,v in data.groupby('arm'):
            if arm in ('A','AW','E','EP','EW','EPW','T-EPW'):
                u,o=v[['U','O']].mean();ax.scatter(o,u);ax.annotate(arm,(o,u))
        ax.set(xlabel='Over-admitted time (s)',ylabel='Unused safe time (s)',title=group)
    fig.tight_layout();fig.savefig(dst/'E1-hold-risk.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,(group,data) in zip(axes,two.groupby('cohort')):
        for arm,v in data.groupby('arm'):
            g,r=v[['G','R']].mean();ax.scatter(r,g);ax.annotate(arm,(r,g),fontsize=6)
        ax.set(xlabel='Risk (%)',ylabel='Delivered goodput (Mbps)',title=group)
    fig.tight_layout();fig.savefig(dst/'E2-goodput-risk.pdf');plt.close(fig)
    from extra_results import extras
    extras()
    put(ROOT/'receipts/report.json',dict(files={p.name:digest(p) for p in dst.iterdir() if p.is_file()},worlds=96,main_endpoints=1536,extra=384))
