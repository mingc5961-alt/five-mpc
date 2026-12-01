"""Replay four frozen gates on the same AMOVFLY receipts; compare the issued G deadline."""
from pathlib import Path
import sys
import importlib.util
import json
from hashlib import sha256

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
spec=importlib.util.spec_from_file_location('capped_four_arm_replay',WORK/'capped_entry_pilot/replay.py')
replay=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

be = replay.be
METRICS = ['position_m','position_m_3s','angle_deg','beam_pass_pct','life_s','issued_s',
           'valid_hold_s','missed_s','unsafe_s','deadline_mae_s','unsafe_issues_pct','loss9_s']


def flight_metrics(w,index):
    _,paid_all,truth_all = be.bn.fr.load_flight(w)
    ix = be.bn.thin(paid_all,2)
    rows = be.restricted(paid_all,ix)
    truth = truth_all[ix]
    t = np.array([r[1].t for r in rows])
    points = np.stack([r[1].position for r in rows])
    users = [np.arange(len(rows))]
    assert len(rows)==25 and np.allclose(np.diff(t),7.)
    _,fixed = be.sim.features(t,points,users)
    _,oldlib,_ = be.bn.cr.evidence(rows)
    assert not np.any(oldlib['count'])
    lib,_ = be.sim.libraries(t,points,users,oldlib,sparse_index=index)
    for k in ('short','long'):
        replay.audit_library(lib[k], points)
    mask = np.ones(len(rows),bool)
    scores = []
    with np.load(be.bn.CACHE/(w['flight_id']+'-2.npz')) as cache:
        np.testing.assert_array_equal(cache['index'],ix)
        np.testing.assert_array_equal(cache['t'],t)
        for b in ('raw','tuned'):
            native,width = cache[b+'_c'],cache[b+'_w']
            memory = be.sim.memory
            e,_,l,cfg = be.bn.cr._weights(b)
            local = memory.local_predict(native,memory.local_inputs(rows,native,mask),l,cfg['L'])
            external = {k:native+memory.combine(e,memory.external_inputs(native,width,lib[k],mask))[0]
                        for k in ('short','long')}
            paths,choices={},{}
            for arm,(with_entry,feedback) in replay.ARMS.items():
                s = external['short'] if with_entry else native
                g = external['long'] if with_entry else native
                ctr,d = replay.center_router.route_centers(t,points,native,s,local,feedback_mode=feedback)
                choices[arm] = d['choice']
                paths[arm]=replay.apply_authorized_long(ctr,choices[arm],native,local,s,g)
            np.testing.assert_array_equal(paths['legacy'],native)
            unique,indices,lookups = be.sim.score.gather(paths)
            metric = be.sim.score.score_unique(unique,indices,truth,width,fixed,b)
            for arm,lookup in lookups.items():
                scores.append(pd.DataFrame(dict(flight=w['flight_id'],date=w['session'].split()[0],
                    ordinal=np.arange(1,len(t)+1),t=t,backbone=b,arm=arm,choice=choices[arm],
                    **{k:metric[k][lookup] for k in METRICS})))
    return pd.concat(scores,ignore_index=True)


def aggregate(events):
    summaries=[]; differences=[]
    pairings=[('feedback_only','legacy'),('entry_only','legacy'),('both','legacy'),
              ('both','feedback_only'),('both','entry_only')]
    for panel,table in [('all25',events),('common13',events[events.ordinal%2==1])]:
        for (b,arm),df in table.groupby(['backbone','arm']):
            summaries.append(dict(panel=panel,backbone=b,arm=arm,
                n=len(df),**df[METRICS].mean().to_dict()))
        for b,df in table.groupby('backbone'):
            grouped=df.groupby(['date','flight','arm'])[METRICS].mean().unstack('arm')
            groups={a:grouped.xs(a,axis=1,level='arm') for a in replay.ARMS}
            diff={a+' - '+ref:groups[a]-groups[ref] for a,ref in pairings}
            diff['interaction']=groups['both']-groups['feedback_only']-groups['entry_only']+groups['legacy']
            for name,frame in diff.items():
                day_groups=frame.groupby('date')
                n=day_groups.size().to_numpy()
                weights=np.random.default_rng(20261130).multinomial(len(n),np.ones(len(n))/len(n),size=5000)
                boots=(weights@day_groups.sum().to_numpy())/(weights@n)[:,None]
                lower,upper=np.percentile(boots,[2.5,97.5],axis=0)
                for j,m in enumerate(METRICS):
                    differences.append(dict(panel=panel,backbone=b,contrast=name,metric=m,
                         delta=frame[m].mean(),lo95=lower[j],hi95=upper[j],n_flights=len(frame),n_days=len(n)))
    return pd.DataFrame(summaries),pd.DataFrame(differences)


if __name__=='__main__':
    wins=be.bn.fr.windows()
    index=be.capped_donor_index()
    pieces=[]
    for i,w in enumerate(wins):
        pieces.append(flight_metrics(w,index))
        if i%10==0: print(i+1,w['flight_id'],flush=True)
    events=pd.concat(pieces,ignore_index=True)
    assert len(events)==59*25*8
    keys=['flight','ordinal','backbone','arm']
    ref=pd.read_csv(WORK/'capped_entry_pilot/events.csv.gz').set_index(keys).sort_index()
    new=events.set_index(keys).sort_index()
    assert new.index.is_unique and ref.index.equals(new.index)
    np.testing.assert_array_equal(new.choice,ref.choice)
    np.testing.assert_allclose(new[list(replay.METRICS)],ref[list(replay.METRICS)],atol=1e-11,rtol=0)
    np.testing.assert_allclose(new.deadline_mae_s,new.missed_s+new.unsafe_s,atol=1e-12,rtol=0)
    summary,contrasts=aggregate(events)
    events.to_csv(HERE/'events.csv.gz',index=False)
    summary.to_csv(HERE/'summary.csv',index=False)
    contrasts.to_csv(HERE/'contrasts.csv',index=False)
    audit=dict(n_flights=events.flight.nunique(),days=events.date.nunique(),n=len(events),matches_prior_geometry=True,
               cost_per_paid_prefix_s=.0031,
               source={Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest()
                       for m in (be,be.sim,be.sim.score,be.sim.source,be.sim.source.phase,replay.center_router)})
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
