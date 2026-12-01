"""Choose a UAV center using only model paths and already-paid positions."""
import numpy as np


MAIN_FEEDBACK_MODE = 'paid_sparse_7s'
GRID = np.arange(21) * 0.5
EVAL_KNOTS = np.array([4, 6, 10])
MOTION_EPS_M = 0.001
MATURE_RECEIPTS = 4
RECENT_RECEIPTS = 6
MIN_COMPARISONS = 3
BRANCHES = ('native', 'local', 'external')  # Tie preference for local history.


def _point(paths, origin, elapsed):
    step = np.clip(elapsed / 0.5, 0, len(GRID)-1)
    k = int(np.floor(step))
    return paths[:,origin,k] + (step-k)*(paths[:,origin,min(k+1,len(GRID)-1)]-paths[:,origin,k])


def _settle(i, t, paid, paths):
    """One voting block per new paid position, even though two old forecasts are checked."""
    if i < 4:
        return None
    starts = np.arange(max(2, np.searchsorted(t[:i], t[i]-10.-1e-8)), i)
    elapsed = t[i]-t[starts]
    short = np.flatnonzero((elapsed >= 2.-1e-8) & (elapsed <= 5.+1e-8))
    long = np.flatnonzero((elapsed > 5.+1e-8) & (elapsed <= 10.+1e-8))
    if not len(short) or not len(long):
        return None
    j1 = short[np.argmin(abs(elapsed[short]-3.5))]
    j2 = long[np.argmin(abs(elapsed[long]-7.))]
    predictions = np.stack([_point(paths, starts[j], elapsed[j]) for j in (j1,j2)])
    errors = np.linalg.norm(predictions-paid[i], axis=-1)
    distinct = np.max(np.linalg.norm(predictions-predictions[:,:1],axis=-1),axis=0) > MOTION_EPS_M
    return (2*errors[0]+errors[1])/3., distinct


def _settle_single_long(i, t, paid, paths, max_age):
    """Score one actual paid endpoint when only the longer validation band exists."""
    start = np.searchsorted(t[:i], t[i]-max_age-1e-8)
    ages = t[i]-t[start:i]
    near = (ages >= 2.-1e-8) & (ages <= 5.+1e-8)
    far = np.flatnonzero((ages > 5.+1e-8) & (ages <= max_age+1e-8))
    if near.any() or not far.size:
        return None
    offset = far[np.argmin(np.abs(ages[far]-7.))]
    predictions = _point(paths, start+offset, ages[offset])
    errors = np.linalg.norm(predictions-paid[i], axis=-1)
    distinct = np.linalg.norm(predictions-predictions[0], axis=-1) > MOTION_EPS_M
    return errors, distinct


def _statistics(history, branch):
    credited = [err[0]-err[branch] for err,active in history if active[branch]]
    n = len(credited)
    if not n:
        return 0, 0., 0.
    gain = np.asarray(credited)
    penalty = gain.std(ddof=1)/np.sqrt(n) if n>1 else 0.
    return n, np.mean(gain>0), gain.mean()-penalty


def route_centers(t, paid_xyz, native, external, local, *, external_enabled=True,
                  local_enabled=True, preserve_native=True, feedback_mode='legacy',
                  sparse_entry=None):
    """Return chosen N×21×3 paths and a dictionary of N scalar-field vectors.

    The candidate bank remains owned by the caller. Disabling a branch affects
    only the delivered center. Inputs are chronological 0:.5:10 s forecast paths.
    paid_sparse_v1 admits single-long paid feedback for local and short-external
    shadows. Scores from the single- and paired-band objectives are kept separate.
    The current policy caps new single-band evidence at 7 s; paired evidence keeps its original bands.
    A sparse retrieval can supply its per-issue fallback mask. Without it, the
    observed span of the three latest fixes identifies queries outside the
    normal 10 s entry. The index, not this router, enforces donor availability.
    """
    if feedback_mode not in ('legacy','paid_sparse_v1','paid_sparse_7s'):
        raise ValueError(f'Unknown paid-feedback mode: {feedback_mode}')
    sparse_enabled = feedback_mode != 'legacy'
    single_max_age = 7. if feedback_mode == 'paid_sparse_7s' else 10.
    t=np.asarray(t,dtype=float)
    paid=np.asarray(paid_xyz,dtype=float)
    paths=np.stack([np.asarray(a,dtype=float) for a in (native,local,external)])
    if t.ndim != 1 or (np.diff(t)<=0).any() or paid.shape!=(len(t),3) or paths.shape!=(3,len(t),21,3):
        raise ValueError('Expect increasing paid times, N×3 positions and three N×21×3 forecasts.')
    if not all(np.isfinite(x).all() for x in (paths,paid,t)):
        raise ValueError('Paid input and forecasts must be finite.')
    if not np.allclose(paths[:,:,0],paid[None],rtol=0,atol=1e-7):
        raise ValueError('Every branch must start at the paid anchor.')
    if sparse_entry is not None:
        sparse_entry=np.asarray(sparse_entry)
        if not sparse_enabled or sparse_entry.dtype!=bool or sparse_entry.shape!=t.shape:
            raise ValueError('sparse_entry requires sparse feedback and one Boolean per receipt.')
    elif sparse_enabled:
        sparse_entry=np.zeros(t.shape,dtype=bool)
        sparse_entry[2:]=t[2:]-t[:-2]>10.+1e-8
    out=np.empty_like(paths[0])
    diag={'choice':np.full(len(t),'native',dtype='U8'), 'reason':np.empty(len(t),dtype='U32'),
          'cold':np.empty(len(t),bool),'mature_receipts':np.zeros(len(t),int),
          'native_recent_m':np.full(len(t),np.nan)}
    for name in BRANCHES[1:]:
        for stat in ('comparisons','win_rate','score_m','current_step_m','eligible'):
            diag[name+'_'+stat]=np.zeros(len(t))
    steps=np.linalg.norm(paths[:,:,EVAL_KNOTS]-paths[:1,:,EVAL_KNOTS],axis=-1).mean(axis=-1)
    enabled=(False,local_enabled,external_enabled)
    records=[]
    mature_count=0
    single_records=[]
    single_count=0
    if sparse_enabled:
        diag.update(feedback_band=np.full(len(t),'none',dtype='U12'),
                    paired_receipts=np.zeros(len(t),int),single_receipts=np.zeros(len(t),int),
                    uses_single_history=np.zeros(len(t),bool))
    for i in range(len(t)):
        block=_settle(i,t,paid,paths)
        records.append(block)
        if block is not None:
            mature_count+=1
        history=records
        use_single_history=False
        if sparse_enabled:
            single = _settle_single_long(i,t,paid,paths,single_max_age) if block is None else None
            single_records.append(single)
            if single is not None:
                single_count+=1
                diag['feedback_band'][i]='single_long'
            elif block is not None:
                diag['feedback_band'][i]='paired'
            past_horizon=i>0 and t[i]-t[i-1]>GRID[-1]+1e-8
            use_single_history=single is not None or (block is None and (sparse_entry[i] or past_horizon))
            if use_single_history:
                history=single_records
            diag['uses_single_history'][i]=use_single_history
            diag['single_receipts'][i]=single_count
            diag['paired_receipts'][i]=mature_count
        recent=[r for r in history[-RECENT_RECEIPTS:] if r is not None]
        radius=np.median([err[0] for err,_ in recent]) if recent else np.nan
        count=single_count if use_single_history else mature_count
        cold=count<(MIN_COMPARISONS if use_single_history else MATURE_RECEIPTS)
        diag['native_recent_m'][i]=radius
        diag['cold'][i]=cold
        diag['mature_receipts'][i]=count
        passing=[]
        active=[]
        for branch,name in enumerate(BRANCHES[1:],1):
            n,win,score=_statistics(recent,branch)
            step=steps[branch,i]
            moved=enabled[branch] and step>MOTION_EPS_M
            eligible=(moved and n>=MIN_COMPARISONS and win>=2/3 and score>0
                      and step<=2*radius)
            for k,val in [('comparisons',n),('win_rate',win),('score_m',score),
                          ('current_step_m',step),('eligible',eligible)]:
                diag[name+'_'+k][i]=val
            if moved:
                active.append((branch,score))
            if eligible:
                passing.append((branch,score))
        selected=0
        if cold:
            if not use_single_history and enabled[2] and steps[2,i]>MOTION_EPS_M:
                selected,reason=2,'cold_external'
            else:
                reason='sparse_wait' if use_single_history else 'cold_native'
        else:
            options=passing if preserve_native else active
            if options:
                selected=max(options,key=lambda item:item[1])[0]
                reason='paid_gain' if preserve_native else 'forced_memory'
                if use_single_history and preserve_native:
                    reason='sparse_paid_gain'
            else:
                reason='native_veto' if active else 'no_current_correction'
        diag['reason'][i]=reason
        diag['choice'][i]=BRANCHES[selected]
        out[i]=paths[selected,i]
    return out,diag
