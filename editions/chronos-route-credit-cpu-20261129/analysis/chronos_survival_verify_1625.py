from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
root=Path('/data/chen/chronos_dual');sys.path.insert(0,str(root/'src'))
from settings import write
from signals import HOLDS
from experiment_stats import ci
import pandas as pd, numpy as np, pickle,gzip
cohorts=['R16','M8']; ages=np.array([2.,3.,5.]); idx=np.searchsorted(HOLDS,ages)
def analyze(q):
    pair,co=q
    tag=f'confirm-{pair:02d}-{co}'
    with gzip.open(root/'scores'/tag/'decisions.pkl.gz','rb') as f:decisions=pickle.load(f)
    with gzip.open(root/'panels'/f'{tag}.pkl.gz','rb') as f:panel=pickle.load(f)['rows']
    evals=pickle.loads((root/'prefixes'/tag/'evaluation.pkl').read_bytes())
    mapping={r['key']:(r,y) for r,y in zip(panel,evals,strict=True)}
    rows=[]
    for t in decisions:
        row,label=mapping[t['key']]
        assert t['life']==label[0] and t['uid']==row['uid']
        y=t['life']>=ages
        for arm in ['A','E','EP','T-EP']:
            side='time' if arm.startswith('T-') else 'space'
            weights=t['arms'][arm]['posterior']
            s=weights[0]*t['s0'][idx]
            if len(weights)>1:s+=weights[1:]@(row[side]['lives'][:,None]>=ages[None,:])
            sq=(s-y)**2
            for k,age in enumerate(ages):
                primary=row['n'] in [6,8,12,24,40] and label[1][age,0]=='same_direction_revisit'
                rows.append((arm,row['n'],age,primary,sq[k]))
    frame=pd.DataFrame(rows,columns=['arm','n','age','primary','brier'])
    part=frame[frame.primary].groupby(['arm','n','age']).brier.mean().groupby('arm').mean()
    overall=frame.groupby('arm').brier.mean()
    return [(pair,co,a,p,v) for p,d in [('primary',part),('all',overall)] for a,v in d.items()]
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows=sum(pool.map(analyze,[(i,c) for i in range(48) for c in cohorts]),[])
    frame=pd.DataFrame(rows,columns=['seed','cohort','arm','stratum','Brier'])
    out=[];rng=np.random.default_rng(20261129)
    for (co,st),v in frame.groupby(['cohort','stratum']):
        mat=v.pivot(index='seed',columns='arm',values='Brier')
        for a,b in [('E','A'),('EP','E'),('EP','T-EP'),('EP','A')]:
            out.append(dict(cohort=co,stratum=st,method=a,reference=b,method_score=mat[a].mean(),reference_score=mat[b].mean(),**ci(mat[a]-mat[b],rng)))
    df=pd.DataFrame(out)
    write(root/'receipts/路线记忆_寿命概率确认集.csv',df.to_csv(index=False).encode()); print(df.round(6).to_string(index=False))
