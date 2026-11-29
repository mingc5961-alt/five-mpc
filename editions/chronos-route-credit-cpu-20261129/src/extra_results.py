from settings import *
from signals import *
from panels import unpack
from heads import utility
from collections import Counter,defaultdict
import csv,gzip,pickle,time
import pandas as pd
from experiment_stats import ci

def extras():
    dst=ROOT/'report';dst.mkdir(exist_ok=True)
    part=[];gate=[];cal=[];fusion=[];rep=[];resource=[]
    rng=np.random.default_rng(20261129)
    for i in range(48):
        for co in ('R16','M8'):
            key=f'confirm-{i:02d}-{co}';df=pd.read_csv(ROOT/'scores'/key/'scores.csv.gz')
            # Each paired comparison uses the same actual age/prefix and scoring set.
            index=['uid','t','age','h','stratum','group','natural','lap']
            paired=df[df.arm.isin(['EPW','T-EPW'])]
            records=paired.pivot(index=index,columns='arm',values='J')
            holds=paired.pivot(index=index,columns='arm',values='hold')
            records['decision_changed']=holds['EPW'].ne(holds['T-EPW'])
            records=records.reset_index()
            for group,v in records.groupby(['stratum','natural','lap']):
                d=v['T-EPW']-v['EPW']
                part.append(dict(pair=i,cohort=co,stratum=group[0],natural=group[1],lap=group[2],queries=len(v),changed=float(v['decision_changed'].mean()),useful=float((d>0).mean()),harmful=float((d<0).mean()),gain=float(d.clip(lower=0).mean()),harm=float((-d).clip(lower=0).mean())))
            controls=['均匀','距离','单一标量门','仅候选自适应','联合K+1归一化','屏蔽旧后续','E']
            for arm,v in df[df.arm.isin(controls+['T-E','学习表示普通融合'])].groupby('arm'):
                r=dict(pair=i,cohort=co,arm=arm,**{k:float(v[k].mean()) for k in ('U','O','J')})
                if arm in controls:fusion.append(r)
                if arm in ('T-E','学习表示普通融合','E','距离'):rep.append(r)
            with gzip.open(ROOT/'scores'/key/'decisions.pkl.gz','rb') as f:traces=pickle.load(f)
            props=[r for r in traces if r['arms']['EPW']['proposal']<r['arms']['EPW']['pre']]
            take=sum(r['arms']['EPW']['applied'] for r in props)
            selected=set(rng.choice(len(props),take,replace=False).tolist()) if take else set()
            for j,r in enumerate(props):
                a=r['arms']['EPW'];gate.append(dict(pair=i,cohort=co,prefix=r['key'],applied=a['applied'],random_matched=j in selected,J_learned=utility(a['hold'],r['life']),J_matched=utility(a['proposal'] if j in selected else a['pre'],r['life'])))
            for h in (2,3,5):
                p=np.array([r['s0'][list(HOLDS).index(h)] for r in traces]);y=np.array([r['life']>=h for r in traces])
                cal.append(dict(pair=i,cohort=co,age=h,n=len(y),brier=float(np.mean((p-y)**2))))
    for name,v in [('participation',part),('warning-matched',gate),('native-calibration',cal),('fusion-ablation',fusion),('representation-ablation',rep)]:pd.DataFrame(v).to_csv(dst/f'{name}.csv',index=False)
    put(ROOT/'receipts/fusion-audit.json',dict(world_rows=len(fusion),file_sha=digest(dst/'fusion-ablation.csv')))
    put(ROOT/'receipts/representation-audit.json',dict(world_rows=len(rep),file_sha=digest(dst/'representation-ablation.csv')))
    risk=[]
    for path in (ROOT/'episodes').glob('*.json'):
        r=read(path)
        resource.append(dict(world=r['world'],split=r['split'],rule=r['rule'],scale=r['scale'],seconds=r['seconds'],cache_hits=r['cache_hits'],forwards=r['cache_misses']))
        if r['rule'] in ('VALUE-EPW','VALUE-T-EPW') and r['split']=='confirm':
            risk.append(dict(world=r['world'],cohort=r['cohort'],method=r['rule'],scale=r['scale'],G=r['result']['G_mbps'],R=r['result']['R']*100))
    pd.DataFrame(risk).to_csv(dst/'risk-transfer.csv',index=False)
    pd.DataFrame(resource).to_csv(dst/'episode-resources.csv',index=False)
    put(ROOT/'receipts/resource-final.json',dict(episodes=len(resource),samples_sha=digest(ROOT/'logs/resource-samples.csv'),table_sha=digest(dst/'episode-resources.csv')))
