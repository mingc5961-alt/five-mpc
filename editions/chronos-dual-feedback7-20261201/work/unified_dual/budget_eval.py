"""Causal replay after thinning original receipts; pair issues and mission clock across budgets."""
import argparse
import hashlib
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
import budget_native as bn
from budget_native import HERE, WORK
import sim_full as sim
from lap_phase import phase_features
from center_router import MAIN_FEEDBACK_MODE, route_centers
from dual_router import apply_authorized_long
from pilot_truth import load_truth
from score import score_unique, gather, score180
from score_phase import prior

PART=HERE/'budget_parts'
SAVE=HERE/'budget_centers'
CLOCK=(np.arange(900)+.5)*.2
STRIDES=(1,2,4)
ARMS=('native','dual')
FITS=WORK/'raw180'/'fits'
for folder in (PART,SAVE):
    folder.mkdir(exist_ok=True)


def atomic_csv(frame,path):
    tmp=path.with_suffix('.tmp')
    frame.to_csv(tmp,index=False,compression='gzip' if path.suffix=='.gz' else None)
    tmp.replace(path)


def restricted(paid,indices):
    hashes={}
    rows=[]
    for j in indices:
        u,obs,*_=paid[j]
        h=hashes.setdefault(u,hashlib.sha256())
        h.update(np.asarray([obs.t,*obs.raw],dtype='<f8').tobytes())
        rows.append((u,obs,h.hexdigest(),None,None))
    return rows


def make_libraries(xyz,t,users,*,sparse_index=None):
    n=len(t)
    def empty_lib():
        return dict(paths=np.full((n,8,21,3),np.nan),costs=np.full((n,8),np.nan),
                    stretches=np.full((n,8),np.nan),count=np.zeros(n,dtype=int))
    libs=[empty_lib(),empty_lib()]
    phase=np.zeros(n,bool)
    for ix in users:
        hints=phase_features(xyz[ix],t[ix])
        for i,k in enumerate(ix):
            hint=hints[i]
            phase[k]=hint is not None
            if i<2:
                continue
            prefix=ix[:i+1]
            if sparse_index is None:
                if t[k]-t[ix[i-2]]>10:
                    continue
            elif sim.source.phase.entry_mode(t[prefix]) == 'unavailable':
                continue
            for window,lib in zip(('legacy',40),libs,strict=True):
                packet=sim.source.query(xyz[prefix],t[prefix],window,hint,*sim.donor_bank(),
                                        sparse_index=sparse_index)
                if packet is None:
                    continue
                q=len(packet['flight_ids'])
                lib['count'][k]=q
                for name in ('paths','costs','stretches'):
                    lib[name][k,:q]=packet[name]
    return libs,phase


def routed(paid,native,width,b,libs,users,t,xyz,*,feedback_mode=MAIN_FEEDBACK_MODE):
    mask=np.ones(len(native),bool)
    eweights,_,lweights,config=bn.cr._weights(b)
    support=sim.memory.local_inputs(paid,native,mask)
    local=sim.memory.local_predict(native,support,lweights,config['L'])
    ext=[native+sim.memory.combine(eweights,sim.memory.external_inputs(native,width,l,mask))[0] for l in libs]
    full=np.empty_like(native)
    choice=np.empty(len(t),dtype='U8')
    cold=np.empty(len(t),bool)
    for ix in users:
        short,diag=route_centers(t[ix],xyz[ix],native[ix],ext[0][ix],local[ix],feedback_mode=feedback_mode)
        choice[ix]=diag['choice']
        cold[ix]=diag['cold']
        full[ix]=apply_authorized_long(short,choice[ix],native[ix],local[ix],ext[0][ix],ext[1][ix])
    return full,choice,cold


@lru_cache(maxsize=1)
def capped_donor_index():
    traces, _, _ = sim.donor_bank()
    return sim.source.phase.SparseCadenceIndex(traces)


def predict_dual(paid,native,width,backbone):
    """Replay the feedback-only controller on paid observations, in receipt order.

    Each row's predicted path is causal. Rows can belong to different aircraft.
    The returned components are the signed paths, choices, cold flags, two
    candidate libraries and phase-support flags (the last two are diagnostics).
    """
    if backbone not in ('raw','tuned'):
        raise ValueError('Use a raw or tuned backbone')
    uid=np.array([row[0] for row in paid])
    t=np.array([row[1].t for row in paid])
    xyz=np.array([row[1].position for row in paid],dtype=float)
    users=[np.flatnonzero(uid==u) for u in np.unique(uid)]
    if not len(paid) or any(np.any(np.diff(t[ix])<=0) for ix in users):
        raise ValueError('Expected nonempty, chronological paid prefixes per aircraft')
    libs,phase=make_libraries(xyz,t,users)
    paths,choices,cold=routed(paid,native,width,backbone,libs,users,t,xyz)
    return paths,choices,cold,libs,phase


# Preserve the former server-facing call name while using the current policy.
predict_capped_dual = predict_dual


def dense(domain,ident,b,t):
    if domain=='field':
        with (np.load(WORK/'real_transfer'/'events'/f'{ident}.npz') as arc,
              np.load(WORK/'history_three_role'/'centers'/f'{ident}.npz') as ctr,
              np.load(WORK/'site_transfer'/'widths'/f'{ident}.npz') as spread):
            np.testing.assert_array_equal(arc['t'],t)
            np.testing.assert_array_equal(ctr['t'],t)
            native=arc[b+'_native_center']
            tag=b+'_dual7to40'
            return (native,prior.tube_at(native,spread[b]),ctr[tag],ctr[tag+'_choice'],ctr[tag+'_cold'],
                    ctr['w7_count'],ctr['w40_count'],ctr['phase_supported'])
    with (np.load(sim.CENTERS/f'{b}-{ident}.npz') as arc,
          np.load(WORK/'raw180'/'external_cache'/f'confirm-{ident}.npz') as legacy):
        np.testing.assert_array_equal(arc['t'],t)
        # Full-cadence sim archives log the choice and eligibility; cold can be derived
        # independently because its maturity condition depends only on paid times.
        cold=cold_by_time(arc['uid'],t)
        np.testing.assert_array_equal(legacy['count'],arc['candidate_count'])
        return (arc['native'],arc['native_tube'],arc['dual'],arc['dual_choice'],cold,
                legacy['count'],arc['candidate_count'],arc['phase_supported'])


def cold_by_time(uid,t):
    result=np.ones(len(t),bool)
    for u in np.unique(uid):
        ix=np.flatnonzero(uid==u)
        matured=0
        for i,j in enumerate(ix):
            ages=t[j]-t[ix[2:i]]
            matured+=int(i>=4 and ((ages>=2.-1e-8)&(ages<=5.+1e-8)).any() and ((ages>5.+1e-8)&(ages<=10.+1e-8)).any())
            result[j]=matured<4
    return result


def interpolate(table,rows,age,dt):
    f=np.clip(age/dt,0,table.shape[1]-1)
    j=np.floor(f).astype(int)
    return table[rows,j]+(f-j)[:,None]*(table[rows,np.minimum(j+1,table.shape[1]-1)]-table[rows,j])


def coverage(t):
    prev=np.searchsorted(t,CLOCK,side='right')-1
    age=CLOCK-t[np.maximum(prev,0)]
    return prev,age,(prev>=0)&(age<=10.)


def mission(rows,truth,t,users,common_clock,centers,hold,life,tag):
    result=[]
    for u,ix in enumerate(users):
        prev,age,ok=coverage(t[ix])
        keep=ix[prev[ok]]
        a=age[ok]
        actual=interpolate(truth,keep,a,.02)
        p=interpolate(centers,keep,a,.5)
        err=np.linalg.norm(p-actual,axis=1)
        angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(p,actual),axis=-1),(p*actual).sum(axis=-1)))
        gain=score180.array_gain(score180.angles(p),score180.angles(actual),(32,32))
        loss=10*np.log10(1024/gain)
        good=loss<=3
        admitted=a<=hold[keep]
        on_common=common_clock[u][ok]
        assert on_common.any() and on_common.sum()==common_clock[u].sum()
        assert np.isfinite(err).all() and np.isfinite(angle).all()
        N=len(CLOCK)
        def fraction(mask):
            return 100*mask.sum()/N
        result.append(dict(**tag,uid=int(rows[ix[0]][0]),ticks=N,available_ticks=int(ok.sum()),
                           common_ticks=int(on_common.sum()),fixes=len(ix),coverage_pct=fraction(ok),
                           successful_beam_pct_all_clock=fraction(good),within_signed_and_3db_pct_all_clock=fraction(good&admitted),
                           signed_while_above3db_pct_all_clock=fraction((~good)&admitted),
                           signed_within_first_exit_pct_all_clock=fraction(admitted&(a<=life[keep])),
                           missed_usable_pct_all_clock=fraction((~admitted)&(a<=life[keep])),
                           mean_age_supported_s=a.mean(),mean_age_on_common_s=a[on_common].mean(),
                           position_m_on_common=err[on_common].mean(),angle_deg_on_common=angle[on_common].mean(),
                           loss_db_on_common=loss[on_common].mean(),beam_pass_pct_on_common=100*good[on_common].mean()))
    return result


def evaluate(domain,ident,ref,stride):
    dest=PART/f'{ident}-{stride}-events.csv.gz'
    if dest.is_file() and (PART/f'{ident}-{stride}-clock.csv').is_file():
        return
    if domain=='field':
        _,all_paid,all_truth=bn.fr.load_flight(ref)
    else:
        all_paid=bn.paid_rows(domain,ref)
        all_truth,_=load_truth('confirm',ref,domain,all_paid)
    base_t=np.array([r[1].t for r in all_paid])
    base_uid=np.array([r[0] for r in all_paid])
    common_clock=[]
    for uid in np.unique(base_uid):
        ts=base_t[base_uid==uid]
        common_clock.append(np.logical_and.reduce([coverage(ts[::s])[2] for s in STRIDES]))
    common=bn.thin(all_paid,4)
    original=bn.thin(all_paid,stride)
    rows=restricted(all_paid,original)
    t=base_t[original]
    uid=base_uid[original]
    users=[np.flatnonzero(uid==u) for u in np.unique(uid)]
    xyz=np.stack([r[1].position for r in rows])
    ordinal,fixed=sim.features(t,xyz,users)
    truth=all_truth[original]
    events=[]; calendar=[]
    if stride!=1:
        libs,phase=make_libraries(xyz,t,users)
    for b in ('raw','tuned'):
        if stride==1:
            c,w,full,choice,cold,short,long,phase=dense(domain,ident,b,t)
        else:
            with np.load(bn.CACHE/f'{ident}-{stride}.npz') as cache:
                np.testing.assert_array_equal(cache['index'],original)
                np.testing.assert_array_equal(cache['t'],t)
                np.testing.assert_array_equal(cache['uid'],uid)
                c,w=cache[b+'_c'],cache[b+'_w']
            full,choice,cold=routed(rows,c,w,b,libs,users,t,xyz,feedback_mode='legacy')
            short,long=[l['count'] for l in libs]
        np.testing.assert_array_equal(c[:,0],xyz)
        np.testing.assert_allclose(full[:,0],xyz,atol=1.e-10,rtol=0)
        np.testing.assert_array_equal(cold,cold_by_time(uid,t))
        paths={'native':c,'dual':full}
        p,idx,maps=gather(paths)
        parts=[score_unique(p[j:j+96],idx[j:j+96],truth,w,fixed,b) for j in range(0,len(idx),96)]
        scores={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
        holds={arm:scores['issued_s'][ix] for arm,ix in maps.items()}
        if stride!=1 and domain!='field':
            target=SAVE/f'{b}-{ident}-{stride}.npz'
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as f:
                np.savez_compressed(f,index=original,uid=uid,t=t,xyz=xyz,native=c,dual=full,native_hold=holds['native'],
                                    dual_hold=holds['dual'],dual_choice=choice,native_tube=w,candidate_count=long,phase_supported=phase,
                                    prefix=np.asarray([r[2] for r in rows]))
            tmp.replace(target)
        for arm,ii in maps.items():
            tag=dict(domain=domain,unit=ident,stride=stride,backbone=b,arm=arm)
            calendar+=mission(rows,truth,t,users,common_clock,paths[arm],holds[arm],scores['life_s'][ii],tag)
            frame=pd.DataFrame(dict(**tag,paid_in_mission=len(t),cost_s=len(t)*.0031,index=original,uid=uid,t=t,
                                    ordinal=ordinal,common_issue=np.isin(original,common),short_count=short,long_count=long,
                                    phase_supported=phase,cold=cold,action=choice if arm=='dual' else 'native',
                                    **{k:v[ii] for k,v in scores.items()}))
            # Hold/loss at the right edge of a mission is observable only until second 180.
            events.append(frame[frame.t<=170.+1.e-9])
    atomic_csv(pd.concat(events),dest)
    atomic_csv(pd.DataFrame(calendar),PART/f'{ident}-{stride}-clock.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ready-only',action='store_true')
    parser.add_argument('--follow',action='store_true',help='Consume completed native archives as they arrive and stop after all requested units.')
    parser.add_argument('--domain',default='all')
    opts=parser.parse_args()
    pending=[(d,i,r,s) for d,i,r in bn.experiments() if opts.domain in ('all',d) for s in STRIDES]
    while pending:
        waiting=[]
        for domain,ident,ref,stride in pending:
            ready=(stride==1 and (domain=='field' or (sim.CENTERS/f'tuned-{ident}.npz').exists())) or (bn.CACHE/f'{ident}-{stride}.npz').is_file()
            if (opts.ready_only or opts.follow) and not ready:
                waiting.append((domain,ident,ref,stride))
                continue
            evaluate(domain,ident,ref,stride)
        if not opts.follow: break
        print('remaining budget cells',len(waiting),flush=True)
        pending=waiting
        if pending: time.sleep(12)

if __name__=='__main__':
    main()
