from pathlib import Path
from datetime import datetime
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import gzip,pickle,sys,json
root=Path('/data/chen/chronos_dual')
sys.path.insert(0,str(root/'src'))
from settings import write
from experiment_stats import ci
cohorts=('R16','M8')
rng=np.random.default_rng(20261129)
start=datetime.now().astimezone().isoformat(timespec='seconds')
tags=list(sorted((root/'scores').glob('confirm-*/receipt.json')))
e2list=list(sorted((root/'episodes').glob('main-*.json')))
counts=Counter('-'.join(p.stem.split('-')[1:3]) for p in e2list)
seeds=[]
for i in range(48):
    if min(counts[f'{i:02d}-{c}'] for c in cohorts)<16:break
    seeds.append(i)
assert len(tags)==96
def calc1(p):
    tag=p.parent.name
    _,pair,co=tag.split('-')
    cols=['uid','n','age','h','t','stratum','arm','U','O','J','hold']
    df=pd.read_csv(p.parent/'scores.csv.gz',usecols=cols)
    arms=['EPW','T-EPW','E','A','EP','EW','AW','ROUTE','TIME','SHUFFLE','T-E','错配外库后续','联合错配']
    sub=df[(df.stratum=='same_direction_revisit')&df.n.isin([6,8,12,24,40])&df.age.isin([2,3,5])&(df.h==0)&df.arm.isin(arms)]
    y=sub.groupby(['arm','n','age'])[['U','O','J']].mean().groupby('arm').mean().reset_index()
    y['seed']=int(pair);y['co']=co
    trs=pickle.loads(gzip.decompress((p.parent/'decisions.pkl.gz').read_bytes()))
    agg=Counter(rows=len(trs))
    for t in trs:
        a=t['arms'];v=a['EPW']
        agg['prior_reweighted']+=int(not np.allclose(v['prior'],v['posterior'],rtol=0,atol=1e-10))
        agg['credit_changed_hold']+=int(a['EP']['hold']!=a['E']['hold'])
        agg['warning_proposed']+=int(v['proposal']<v['pre'])
        agg['warning_applied']+=int(v['applied'])
    return y,agg
def main():
    rows=[]
    def contrast(f,family,comparisons,metrics):
        for co in cohorts:
            pp=f[f.co==co].pivot(index='seed',columns='arm',values=metrics)
            for a,b in comparisons:
                for m in metrics:
                    part=pp[m][[a,b]].dropna();d=part[a]-part[b]
                    rows.append(dict(dataset=family,cohort=co,method=a,comparator=b,metric=m,method_mean=part[a].mean(),comparator_mean=part[b].mean(),**ci(d,rng)))
    two=[]
    for p in e2list:
        _,s,c,*_=p.stem.split('-')
        if int(s) not in seeds:continue
        e=json.loads(p.read_bytes());r=e['result']
        assert e['scale']==.75 and len(e['events'])==849
        two.append(dict(seed=int(s),co=c,arm=e['rule'],G=r['G_mbps'],R=100*r['R']))
    two=pd.DataFrame(two).groupby(['seed','co','arm'],as_index=False).mean(numeric_only=True)
    contrast(two,'E2-interim',[(a,b) for a,b in [('VALUE-EPW','VALUE-T-EPW'),('VALUE-E','VALUE-A'),('VALUE-EP','VALUE-E'),('VALUE-EPW','VALUE-EP'),('VALUE-EPW','VALUE-A'),('VALUE-EPW','AoI-DQN-fixed')]],['G','R'])
    print('E2 n',len(seeds),'endpoints completed at snapshot',len(e2list),flush=True)
    for r in rows[:2]+rows[len(rows)//2:len(rows)//2+2]:print(r,flush=True)
    with ProcessPoolExecutor(3) as pool:results=list(pool.map(calc1,tags))
    one=pd.concat([a for a,b in results],ignore_index=True)
    contrast(one,'E1-confirm',[('EPW','T-EPW'),('E','A'),('EP','E'),('EPW','EP'),('EPW','A'),('E','T-E'),('ROUTE','TIME'),('ROUTE','SHUFFLE'),('EPW','联合错配')],['U','O','J'])
    dest=root/'receipts'/('路线记忆_配对效果_'+start[:16].replace('-','').replace(':','').replace('T','_')+'.csv')
    out=pd.DataFrame(rows)
    out['snapshot_time']=start
    write(dest,out.to_csv(index=False).encode())
    print(dest)
    for c in cohorts:
        print(c,sum((b for (a,b),p in zip(results,tags) if p.parent.name.endswith(c)),Counter()))
    for ds in out.dataset.unique():
        print(out[(out.dataset==ds)&(out.metric!='J')].round(5).to_string(index=False,columns=['cohort','method','comparator','metric','method_mean','comparator_mean','n','mean','lower','upper']))
if __name__=='__main__':main()
