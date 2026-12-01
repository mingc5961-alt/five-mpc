"""Cross previous paid-history windows with the pre-existing, frozen own-lap ranker."""
from pathlib import Path
import sys
import csv
import os
from types import SimpleNamespace
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
sys.path[:0]=[str(WORK/'match_length_180'),str(WORK/'phase_match')]
import length_bank
import retrieve as phase

WINDOWS=(20,40,60)
FIELDS=('paths','costs','flight_ids','anchors','stretches')


def expanded_pool(pool, pos, times, window, traces, short_intervals=2):
    start=np.searchsorted(times,times[-1]-window-length_bank.TOLERANCE_S)
    xyz=pos[start:]
    ts=times[start:]-times[-1]
    ok=pool['anchors']+ts[0]*pool['stretch']>=0
    result={k:(v[ok] if k in ('ids','anchors','stretch','rb','cost') else v) for k,v in pool.items()}
    if not ok.any():
        return result,ok,len(ts),float(-ts[0])
    # The reference short match has two intervals on AMOVFLY; irregular
    # schedules may provide a third. Normalize just as in length_bank._rank.
    gaps=np.diff(ts)
    ref=length_bank._sample(traces,result['ids'],result['anchors'][:,None]+ts*result['stretch'][:,None])
    shape=(ref-ref[:,-1:])@result['rb'].swapaxes(1,2)
    err=(xyz-xyz[-1])@pool['axes'].T-shape
    observed=np.linalg.norm(np.diff(xyz,axis=0)/gaps[:,None],axis=1)
    archived=np.linalg.norm(np.diff(ref,axis=1)/gaps[:,None],axis=2)
    speed_err=np.linalg.norm(observed-archived,axis=1)*np.sqrt(short_intervals/len(gaps))
    result['cost']=speed_err/5+np.sqrt(np.mean(err**2,axis=(1,2)))/8
    return result,ok,len(ts),float(-ts[0])


def query(xyz,t,window,phase_hint,traces,tree,turn_index,*,sparse_index=None):
    """Retrieve up to eight packets for one aircraft using the paid prefix only.

    phase_hint is None or a causal dict of leg_progress, tturn and turn; traces,
    tree are external.bank() and turn_index is phase.TurnIndex(traces). Return
    None if no legal donor exists, else the five unpadded candidate arrays.
    Supplying a bank-specific SparseCadenceIndex enables the capped sparse
    entry without changing prefixes eligible under the original 10 s rule.
    """
    xyz,t=np.asarray(xyz),np.asarray(t)
    if (t.ndim!=1 or xyz.shape!=(len(t),3) or not np.isfinite(t).all()
            or not np.isfinite(xyz).all() or (np.diff(t)<=0).any()):
        raise ValueError('Expected consecutive positive-time paid samples for one aircraft')
    pool=phase.original_pool(xyz,t,traces,tree,sparse_index=sparse_index)
    if pool is None:
        return None
    if window!='legacy':
        if not np.isfinite(window) or window<=0:
            raise ValueError('Invalid window length')
        start=np.searchsorted(t,t[-1]-window-length_bank.TOLERANCE_S)
        if len(t)-start<3:
            return None
        short=min(4,len(t))
        if short==4 and t[-1]-t[-4]>10.:
            short-=1
        pool,_,_,_=expanded_pool(pool,xyz,t,window,traces,short_intervals=short-1)
        if not len(pool['ids']):
            return None
    score=pool['cost']
    if phase_hint is not None:
        score=score+np.array([turn_index.discrepancy(fid,a,s,phase_hint) for fid,a,s in
                            zip(pool['ids'],pool['anchors'],pool['stretch'],strict=True)])
    chosen=phase.choose(pool,score,phase.external.K)
    return phase.packets(pool,chosen,traces)


def verify_picks(pool, ix, traces, ref, i):
    packets=phase.packets(pool,ix,traces)
    assert len(ix)==ref['count'][i]
    for k in FIELDS:
        np.testing.assert_allclose(packets[k],ref[k][i,:len(ix)],atol=1e-11,rtol=0)


def process(source,traces,tree,turns,independent_check):
    with (np.load(source) as z, np.load(phase.DEST/source.name) as old):
        xyz,t,prefix=z['paid_xyz'],z['t'],z['prefix']
        np.testing.assert_array_equal(old['prefix'],prefix)
        np.testing.assert_array_equal(old['t'],t)
        archived={k:old[k] for k in (*FIELDS,'count','phase_supported','leg_progress','tturn','turn')}
        results={w:{**{k:archived[k].copy() for k in (*FIELDS,'count','phase_supported')},
                    'prefix':prefix,'t':t,'match_count':np.zeros(len(t),int),
                    'pool_legal':np.zeros(len(t),int),'span_s':np.zeros(len(t))} for w in WINDOWS}
    reference={}
    if independent_check:
        paid=[(0,SimpleNamespace(t=x,position=p)) for x,p in zip(t,xyz,strict=True)]
        reference={win:length_bank.retrieve(paid,win) for win in WINDOWS}
    base_count=archived['count']
    nchanged={w:0 for w in WINDOWS}
    for i in range(len(t)):
        pool=phase.original_pool(xyz[:i+1],t[:i+1],traces,tree)
        if pool is None:
            assert base_count[i]==0
            continue
        assert base_count[i]==8
        dis=np.zeros(len(pool['ids']))
        if archived['phase_supported'][i]:
            features={k:archived[k][i] for k in ('leg_progress','tturn','turn')}
            dis=np.array([turns.discrepancy(fid,a,s,features) for fid,a,s in zip(pool['ids'],pool['anchors'],pool['stretch'],strict=True)])
        verify_picks(pool,phase.choose(pool,pool['cost']+dis,8),traces,archived,i)
        for win in WINDOWS:
            lib=results[win]
            p,legal,n,span=expanded_pool(pool,xyz[:i+1],t[:i+1],win,traces)
            lib['match_count'][i]=n
            lib['span_s'][i]=span
            lib['pool_legal'][i]=len(p['ids'])
            if independent_check:
                verify_picks(p,phase.choose(p,p['cost'],8),traces,reference[win],i)
            ix=phase.choose(p,p['cost']+dis[legal],8)
            if len(ix)!=8:
                raise ValueError(f'Exact eight-candidate equity failed {source.name} {i} {win}: {len(ix)}')
            packets=phase.packets(p,ix,traces)
            for k,values in packets.items():
                lib[k][i]=values
            oldkeys=set(zip(archived['flight_ids'][i],archived['anchors'][i]))
            newkeys=set(zip(packets['flight_ids'],packets['anchors']))
            nchanged[win] += oldkeys!=newkeys
    audit=[]
    for win,lib in results.items():
        np.testing.assert_array_equal(base_count,lib['count'])
        np.testing.assert_array_equal(np.isfinite(lib['paths'][:,:,0,0]).sum(1),base_count)
        if independent_check:
            for k in ('count','match_count','span_s','pool_legal'):
                np.testing.assert_allclose(lib[k],reference[win][k],atol=1e-12,rtol=0)
        folder=HERE/'candidates'/f'w{win}'
        folder.mkdir(exist_ok=True,parents=True)
        dest=folder/source.name
        tmp=dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp,**lib)
        tmp.replace(dest)
        on=base_count>0
        audit.append(dict(flight_id=source.stem,window=win,n=len(t),eligible=int(on.sum()),changed=int(nchanged[win]),
                          points_sum=int(lib['match_count'][on].sum()),span_sum_s=lib['span_s'][on].sum(),
                          phase_n=int(lib['phase_supported'].sum()),min_legal=int(lib['pool_legal'][on].min())))
    return audit


def main():
    traces,tree=phase.external.bank()
    turns=phase.TurnIndex(traces)
    files=sorted(phase.INPUTS.glob('*.npz'))
    assert len(files)==59
    rows=[]
    for j,f in enumerate(files):
        rows.extend(process(f,traces,tree,turns,j in (0,29,58)))
        if j%10==0:
            print(j+1,f.name,flush=True)
    with (HERE/'retrieval_audit.csv').open('w',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print('All windows validated.',flush=True)


if __name__=='__main__':
    main()
