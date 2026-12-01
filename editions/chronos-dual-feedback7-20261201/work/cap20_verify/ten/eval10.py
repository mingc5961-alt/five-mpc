"""Frozen CPU experiment on new measured 10 s prefixes, four paired selector arms."""
from pathlib import Path
import json
from importlib.util import module_from_spec, spec_from_file_location
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
spec = spec_from_file_location('paired_capped_field_replay',WORK/'capped_entry_pilot'/'replay.py')
replay = module_from_spec(spec)
spec.loader.exec_module(replay)

be = replay.be
CADENCE = 10.
BACKBONES = ('raw', 'tuned')


def native_forecasts(w, paid, t):
    # Only a hash-matched forecast built on these exact new 10 s prefixes can be reused.
    target = HERE / 'native' / (w['flight_id']+'.npz')
    prefixes = np.asarray([r[2] for r in paid])
    hashes = np.asarray([be.bn.cr.native.BASE_SHA,be.bn.cr.native.TUNED_SHA])
    if not target.exists():
        rows = be.bn.rebuild(paid, np.arange(len(t)))
        result = dict(t=t, prefixes=prefixes, hashes=hashes)
        for b,model in be.bn.cr.models(4).items():
            q = model.batch(rows)
            outputs = [be.bn.cr.native.forecast(pred,row[1]) for pred,row in zip(q,paid,strict=True)]
            result[b+'_c'], result[b+'_w'] = map(np.stack,zip(*outputs))
        with target.with_suffix('.partial').open('wb') as f:
            np.savez_compressed(f,**result)
        target.with_suffix('.partial').replace(target)
    with np.load(target,allow_pickle=False) as dat:
        np.testing.assert_array_equal(dat['t'],t)
        np.testing.assert_array_equal(dat['prefixes'],prefixes)
        np.testing.assert_array_equal(dat['hashes'],hashes)
        return {b:(dat[b+'_c'],dat[b+'_w']) for b in BACKBONES}


def run():
    start = time.perf_counter()
    (HERE / 'native').mkdir(exist_ok=True)
    reports = []
    counts = []
    for i,w in enumerate(be.bn.fr.windows()):
        fid=w['flight_id']
        _,paid,truth=be.bn.fr.load_flight(w,cadence_s=CADENCE)
        t=np.array([r[1].t for r in paid])
        xyz=np.stack([r[1].position for r in paid])
        n=len(t)
        assert n==17 and np.allclose(np.diff(t),CADENCE)
        assert np.allclose(t[2:]-t[:-2],20)
        assert all(be.sim.source.phase.entry_mode(t[:j+1])=='sparse' for j in range(2,n))
        native_by_model=native_forecasts(w,paid,t)
        ix=np.arange(n)
        users=[ix]
        _,fixed=be.sim.features(t,xyz,users)
        _,plain,_=be.bn.cr.evidence(paid)
        assert not np.any(plain['count'])
        libs,_=be.sim.libraries(t,xyz,users,plain,sparse_index=be.capped_donor_index())
        short,long=libs['short'],libs['long']
        for lib in (short,long):
            replay.audit_library(lib,xyz)
            assert not np.any(lib['count'][:2])
        ident=dict(flight=fid,date=w['session'].split()[0],ordinal=ix+1,time_s=t,
                   short_n=short['count'],long_n=long['count'])
        counts.append(pd.DataFrame(ident))
        for b in BACKBONES:
            native,width=native_by_model[b]
            ew,_,lw,config=be.bn.cr._weights(b)
            mask=np.ones(n,dtype=bool)
            mem=be.sim.memory
            local=mem.local_predict(native,mem.local_inputs(paid,native,mask),lw,config['L'])
            def aggregate(lib):
                return native+mem.combine(ew,mem.external_inputs(native,width,lib,mask))[0]
            ex1,ex2=aggregate(short),aggregate(long)
            paths,choices,diagnostics={},{},{}
            for arm,(external,mode) in replay.ARMS.items():
                es,el=(ex1,ex2) if external else (native,native)
                raw,diag=replay.center_router.route_centers(t,xyz,native,es,local,feedback_mode=mode)
                choices[arm]=diag['choice']
                diagnostics[arm]=dict(local_candidate=(np.linalg.norm(local-native,axis=-1).max(1)>0.001),
                    feedback_band=diag.get('feedback_band',np.repeat('legacy',n)),
                    local_comparisons=diag['local_comparisons'],external_comparisons=diag['external_comparisons'])
                paths[arm]=replay.apply_authorized_long(raw,diag['choice'],native,local,es,el)
            np.testing.assert_array_equal(paths['legacy'],native)
            merged, map_ix, lookup=be.sim.score.gather(paths)
            scored=be.sim.score.score_unique(merged,map_ix,truth,width,fixed,b)
            for arm,idx in lookup.items():
                reports.append(pd.DataFrame(dict(**ident,backbone=b,arm=arm,choice=choices[arm],**diagnostics[arm],
                    **{k:v[idx] for k,v in scored.items()})))
        if i==0 or (i+1)%10==0:
            print(i+1,fid,round(time.perf_counter()-start,1),flush=True)
    events=pd.concat(reports,ignore_index=True)
    assert len(events)==59*17*4*2 and not events.duplicated(['flight','ordinal','arm','backbone']).any()
    events.to_csv(HERE/'events.csv.gz',index=False)
    candidates=pd.concat(counts,ignore_index=True)
    candidates.to_csv(HERE/'candidates.csv',index=False)
    dims=['position_m','position_m_3s','angle_deg','beam_pass_pct','life_s','issued_s',
          'missed_s','unsafe_s','deadline_mae_s','valid_hold_s']
    print(events.columns.to_list(),flush=True)
    dims=[k for k in dims if k in events.columns]
    groups=events.groupby(['backbone','arm'])
    summary=groups[dims].mean().join(pd.crosstab([events.backbone,events.arm],events.choice))
    summary.to_csv(HERE/'summary.csv')
    print(summary.to_string(),flush=True)
    meta=dict(cadence_s=CADENCE,flights=int(events.flight.nunique()),dates=int(events.date.nunique()),
              elapsed_s=time.perf_counter()-start,n_paid=len(candidates),
              short_nonempty=int((candidates.short_n>0).sum()),long_nonempty=int((candidates.long_n>0).sum()))
    (HERE/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf8')


if __name__=='__main__':
    run()
