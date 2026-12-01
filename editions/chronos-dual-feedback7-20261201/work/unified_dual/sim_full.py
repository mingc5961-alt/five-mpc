"""Replay both frozen backbones and all dual-window center ablations on eight 180 s worlds."""
import argparse
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path[:0]=[str(WORK/'three_role'),str(WORK/'three_role_history'),str(WORK/'raw180')]
from center_router import MAIN_FEEDBACK_MODE
import generate_candidates as source
from lap_phase import phase_features
from raw_native import load_native
from pilot_truth import load_paid, ARCHIVE
import memory_model as memory
sys.path.insert(0,str(WORK/'three_role'))
import score
import ext_features
import ledger
from route_variants import role_arms

ARMS_ORDINAL=[1,2,3,4,6,8,12,24,40]
PART=HERE/'sim_parts'
CENTERS=HERE/'sim_centers'


@lru_cache(maxsize=1)
def donor_bank():
    traces,tree=source.phase.external.bank()
    return traces,tree,source.phase.TurnIndex(traces)


def libraries(t,points,users,plain_short,*,sparse_index=None):
    libs={name:{k:v.copy() for k,v in plain_short.items()}
          for name in ('short','long','plain_long')}
    libs['plain_short'] = ({k: v.copy() for k, v in plain_short.items()}
                           if sparse_index is not None else plain_short)
    phase=np.zeros(len(t),bool)
    bank=donor_bank()
    for ix in users:
        hints=phase_features(points[ix],t[ix])
        for j,g in enumerate(ix):
            hint=hints[j]
            phase[g]=hint is not None
            prefix=ix[:j+1]
            def assign(lib,packet):
                count=0 if packet is None else len(packet['flight_ids'])
                lib['count'][g]=count
                for k in source.FIELDS:
                    lib[k][g]=-1 if k=='flight_ids' else np.nan
                    if count:
                        lib[k][g,:count]=packet[k]
            def query(window, phase_hint):
                return source.query(points[prefix],t[prefix],window,phase_hint,*bank,
                                    sparse_index=sparse_index)
            # The upstream short cache was built with the historical 10 s cutoff.
            if sparse_index is not None and source.phase.entry_mode(t[prefix]) == 'sparse':
                plain_local = query('legacy', None)
                assign(libs['plain_short'], plain_local)
                assign(libs['short'], plain_local)
            plain=query(40,None)
            assign(libs['plain_long'],plain)
            if hint is None:
                assign(libs['long'],plain)
                continue
            for name,w in (('short','legacy'),('long',40)):
                assign(libs[name],query(w,hint))
    return libs,phase


def features(t,points,users):
    ordinals=np.empty(len(t),int)
    velocity=np.zeros_like(points)
    for ix in users:
        ordinals[ix]=np.arange(1,len(ix)+1)
        velocity[ix[1:]]=np.diff(points[ix],axis=0)/np.diff(t[ix])[:,None]
    distance=np.linalg.norm(points,axis=1)
    omega=np.linalg.norm(np.cross(velocity,points),axis=1)/distance**2
    return ordinals,np.column_stack([np.log1p(ordinals),np.log(distance),np.log1p(100*omega)])


def all_paths(b,paid,t,points,native,tube,libs,users,legacy,*,feedback_mode=MAIN_FEEDBACK_MODE):
    mask=np.ones(len(t),bool)
    fits=WORK/'raw180'/'fits'
    cfg=json.loads((fits/f'{b}_choice.json').read_bytes())
    local=memory.local_predict(native,memory.local_inputs(paid,native,mask),np.load(fits/f'{b}_L.npy'),cfg['L'])
    external={}
    theta=np.load(fits/f'{b}_external.npy')
    for k,lib in libs.items():
        features=memory.external_inputs(native,tube,lib,mask)
        external[k]=native+memory.combine(theta,features)[0]
    paths={}
    choices={}
    for ix in users:
        part,actions=role_arms(t[ix],points[ix],native[ix],local[ix],external['short'][ix],
                               external['long'][ix],external['plain_short'][ix],external['plain_long'][ix],legacy[ix],
                               feedback_mode=feedback_mode)
        for k,v in part.items():
            if k not in paths:
                paths[k]=np.empty_like(native)
                choices[k]=np.empty(len(t),dtype='U24')
            paths[k][ix]=v
            choices[k][ix]=actions[k]
    return paths,choices


def hold(quantile,mult):
    return np.minimum(10.,np.floor(quantile*mult*50+1e-10)/50.)


def geometric_holds(paths,widths,fixed,b):
    unique,indices,maps=score.gather(paths)
    tube_life=np.concatenate([score.score180.issued(unique[k:k+96],widths[indices[k:k+96]],score.FROZEN_TUBE_FACTOR)
                             for k in range(0,len(indices),96)])
    x=np.column_stack([fixed[indices],np.log1p(tube_life)])
    ref,target,mult=score.deadline_head(b)
    quant=score.compare.base_quantile(score.compare.distances(ref,x),target)
    duration=hold(quant,mult)
    return {k:duration[ix] for k,ix in maps.items()},x[maps['dual']],quant[maps['dual']]


def long_direction_holds(paths,libs,b,g,check):
    tr=score.compare.train(b)
    factors=json.loads((WORK/'life_factorial'/'policies'/f'{b}-R16.json').read_bytes())['frozen']
    extra={}
    details={}
    for w,key in ((7,'short'),(40,'long')):
        e=ext_features.extract(paths['dual'],libs[key],np.arange(len(g)))
        qs,_=score.compare.predict(tr,dict(g=g,e=e,l=np.zeros((len(g),tr['l'].shape[1]))))
        np.testing.assert_allclose(qs['G'],check,rtol=0,atol=1e-12)
        extra[f'dual_E{w}']=hold(qs['E'],factors['E'][0][0])
        extra[f'dual_E{w}_common']=hold(qs['E'],factors['G'][0][0])
        details[f'q_E{w}']=qs['E']
        details.update({f'prob_{w}_{h}s':e[:,jj] for jj,h in ((4,2),(5,3),(6,5))})
    return extra,details


def geometry_panel(paths,choices,b,truth,widths,ev,fixed,info,holds,extra,details):
    unique,idx,maps=score.gather({k:v[ev] for k,v in paths.items()})
    blocks=[score.score_unique(unique[k:k+96],idx[k:k+96],truth,widths[ev],fixed[ev],b)
            for k in range(0,len(idx),96)]
    values={k:np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    rows=[]
    for k,ix in maps.items():
        frame=pd.DataFrame(dict(**info,arm=k,action=choices[k][ev],**{f:v[ix] for f,v in values.items()}))
        np.testing.assert_array_equal(frame.issued_s,holds[k][ev])
        rows.append(frame)
        if k=='dual':
            main=frame
    heads=[]
    for k,v in extra.items():
        fr=main.copy()
        fr['arm']=k
        for f,dv in score.score180._decision(main.life_s.to_numpy(),v[ev]).items():
            fr[f]=dv
        fr['valid_hold_s']=np.minimum(main.life_s,v[ev])
        for f,dv in details.items():
            fr[f]=dv[ev]
        heads.append(fr)
    return pd.concat(rows),pd.concat(heads)


def atomic_csv(frame,path,gzip=False):
    temp=path.with_suffix('.partial')
    frame.to_csv(temp,index=False,compression={'method':'gzip','compresslevel':3,'mtime':0} if gzip else None)
    temp.replace(path)


def run_world(task):
    pair,cohort=task
    tag=f'{pair}-{cohort}'
    PART.mkdir(exist_ok=True); CENTERS.mkdir(exist_ok=True)
    if all((PART/(tag+s)).is_file() for s in ('-events.csv.gz','-network.csv','-heads.csv.gz')):
        return tag+' exists'
    stamp=perf_counter()
    receipt=json.loads((ARCHIVE/'chronos_dual'/'prefixes'/f'confirm-{tag}'/'receipt.json').read_bytes())
    paid=load_paid('confirm',pair,cohort)
    n=load_native('confirm',pair,cohort)
    t,uid,prefix=n['t'],n['uid'],n['prefix']
    np.testing.assert_array_equal(prefix,[row[2] for row in paid])
    points=np.stack([r[1].position for r in paid])
    users=[np.flatnonzero(uid==u) for u in np.unique(uid)]
    ordinal,fixed=features(t,points,users)
    with np.load(WORK/'raw180'/'external_cache'/f'confirm-{tag}.npz') as ref:
        plain={k:ref[k] for k in (*source.FIELDS,'count')}
    libs,phase=libraries(t,points,users,plain)
    summary=[]; events=[]; heads=[]
    split='confirm'
    with np.load(WORK/'raw180'/'fits'/'issued'/f'raw-{tag}.npz') as ref:
        truth=ref['truth']; ev=ref['event']
        np.testing.assert_array_equal(prefix[ev],ref['prefix'])
    np.testing.assert_array_equal(np.sort(ordinal[ev]),np.repeat(ARMS_ORDINAL,16))
    # Published exact deferred accounting vectorizes the same 20 ms public probes and TDMA slots.
    scalar=ledger.space['Ledger']
    ledger.Ledger=ledger.space['DeferredLedger']
    for b in ('raw','tuned'):
        with np.load(WORK/'life_factorial'/'prepared'/f'{b}-confirm-{tag}.npz') as old:
            legacy=old['c']; np.testing.assert_array_equal(old['prefix'],prefix)
        c=n[b+'_center']; tube=n[b+'_tube']
        paths,choices=all_paths(b,paid,t,points,c,tube,libs,users,legacy,feedback_mode="legacy")
        with np.load(WORK/'raw180'/'fits'/'issued'/f'{b}-{tag}.npz') as ref:
            np.testing.assert_allclose(paths['local'][ev],ref[b+'_L'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(legacy[ev],ref[b+'_FULL'],rtol=0,atol=1e-10)
        holds,g,qG=geometric_holds(paths,tube,fixed,b)
        extra,details=long_direction_holds(paths,libs,b,g,qG)
        base=dict(pair=pair,seed=receipt['seed'],cohort=cohort,world=tag,backbone=b)
        info=dict(**base,uid=uid[ev],t=t[ev],prefix=prefix[ev],ordinal=ordinal[ev],event=ev,
                  candidate_count=libs['long']['count'][ev],phase_supported=phase[ev])
        rows,head_rows=geometry_panel(paths,choices,b,truth,tube,ev,fixed,info,holds,extra,details)
        events.append(rows); heads.append(head_rows)
        target=CENTERS/f'{b}-{tag}.npz'
        temp=target.with_suffix('.partial')
        with temp.open('wb') as f:
            np.savez_compressed(f,t=t,uid=uid,prefix=prefix,ordinal=ordinal,scored=ev,
                xyz=points,native_tube=tube,candidate_count=libs['long']['count'],phase_supported=phase,
                q_G=qG,**details,**paths,**{k+'_choice':v for k,v in choices.items()},
                **{k+'_hold':v for k,v in (holds|extra).items()})
        temp.replace(target)
        for arm,center in paths.items():
            durations={arm:holds[arm]}
            if arm=='dual':
                durations.update(extra)
            result=ledger.evaluate(split,pair,cohort,paid,center,durations)
            if pair==24 and cohort=='R16' and b=='raw' and arm=='dual':
                ledger.Ledger=scalar
                reference=ledger.evaluate(split,pair,cohort,paid,center,{arm:holds[arm]})[arm]
                ledger.Ledger=ledger.space['DeferredLedger']
                for f,v in reference.items():
                    np.testing.assert_allclose(result[arm][f],v,rtol=1e-10,atol=1e-8)
            for k,r in result.items():
                summary.append(dict(**base,arm=k,**r))
        print(f'{tag} {b} complete in {perf_counter()-stamp:.2f}s',flush=True)
    atomic_csv(pd.concat(events),PART/(tag+'-events.csv.gz'),True)
    atomic_csv(pd.concat(heads),PART/(tag+'-heads.csv.gz'),True)
    atomic_csv(pd.DataFrame(summary),PART/(tag+'-network.csv'))
    return tag


def combine():
    worlds=[f'{p}-{co}' for p in range(24,28) for co in ('R16','M8')]
    for kind in ('network.csv','events.csv.gz','heads.csv.gz'):
        data=pd.concat([pd.read_csv(PART/(w+'-'+kind)) for w in worlds],ignore_index=True)
        keys=['world','backbone','arm']+([] if kind=='network.csv' else ['uid','ordinal'])
        assert not data.duplicated(keys).any()
        assert set(data.world)==set(worlds)
        atomic_csv(data,HERE/('sim_'+kind),kind.endswith('gz'))
        print('sim_'+kind,len(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--world',nargs=2)
    p.add_argument('--combine',action='store_true')
    args=p.parse_args()
    if args.world:
        print(run_world((int(args.world[0]),args.world[1])))
    elif args.combine:
        combine()
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.jobs) as executor:
            list(executor.map(run_world,[(pair,co) for pair in range(24,28) for co in ('R16','M8')]))
        combine()
