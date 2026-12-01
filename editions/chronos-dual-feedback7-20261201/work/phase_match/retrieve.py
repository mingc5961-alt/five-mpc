"""Rerank the original 64 motion neighbors with compatible completed-loop landmarks."""
from functools import lru_cache
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'raw180'))
import external

FIELDS = ('paths', 'costs', 'flight_ids', 'anchors', 'stretches', 'count')
INPUTS = HERE.parent / 'center_gate_station' / 'inputs'
DEST = HERE / 'retrieved'
HORIZON = 10.
HALF_CHORD = 3.5
GRID_STEP = .5
STANDARD_LOOKBACK_S = 10.
SPARSE_LOOKBACK_S = 20.
SPARSE_INDEX_GAP_S = 7.


def entry_mode(times):
    """Classify the last three paid times before looking at donor or flight data."""
    tail = np.asarray(times[-3:], dtype=float)
    if len(tail) < 3 or not np.isfinite(tail).all():
        return 'unavailable'
    gaps = np.diff(tail)
    if np.any(gaps <= 0):
        return 'unavailable'
    span = tail[-1] - tail[0]
    if span <= STANDARD_LOOKBACK_S:
        return 'standard'
    # Compare the paid timestamp to the absolute cutoff. Subtracting two
    # nonzero timestamps can push a nominal 20 s span one ULP past the limit.
    if tail[-1] <= tail[0] + SPARSE_LOOKBACK_S:
        return 'sparse'
    return 'unavailable'


def _motion_descriptor(first, last):
    """Same five features as the original tree, also accepting a block of anchors."""
    horizontal = external.unit(last[..., :2])
    direction_change = external.unit(last) - external.unit(first)
    lateral = direction_change[..., 1]*horizontal[..., 0] - direction_change[..., 0]*horizontal[..., 1]
    return np.stack((np.linalg.norm(last[..., :2], axis=-1), last[..., 2],
                     np.linalg.norm(first[..., :2], axis=-1), first[..., 2], 3*lateral), axis=-1)


class SparseCadenceIndex:
    """Reusable coarse search at the reference 7 s cadence; rerank at exact paid times."""
    def __init__(self, traces):
        self.traces = traces
        duration = (traces.shape[1] - 1) * external.DT
        self.anchors = external.ANCHORS[(external.ANCHORS >= 2*SPARSE_INDEX_GAP_S)
                                        & (external.ANCHORS + HORIZON <= duration)]
        self.tree = None

    def _build(self):
        from scipy.spatial import cKDTree
        offsets = np.array([-2., -1., 0.]) * SPARSE_INDEX_GAP_S
        sample_idx = np.rint((self.anchors[:, None] + offsets) / external.DT).astype(int)
        desc = np.empty((len(self.traces), len(self.anchors), 5), dtype=float)
        for start in range(0, len(self.traces), 64):
            pts = self.traces[start:start+64, sample_idx].astype(float)
            velocities = np.diff(pts, axis=2) / SPARSE_INDEX_GAP_S
            desc[start:start+len(pts)] = _motion_descriptor(velocities[:, :, 0], velocities[:, :, 1])
        self.tree = cKDTree(desc.reshape(-1, 5))

    def nearest(self, velocities):
        if not len(self.anchors) or not len(self.traces):
            return np.empty(0, int), np.empty(0, float)
        if self.tree is None:
            self._build()
        descriptor = _motion_descriptor(velocities[0], velocities[-1])
        _, flat = self.tree.query(descriptor, k=min(64, self.tree.n))
        ids, ia = np.divmod(np.atleast_1d(flat), len(self.anchors))
        return ids, self.anchors[ia]


def sample(traces, ids, times):
    fractional = times / external.DT
    low = np.floor(fractional).astype(int)
    high = np.minimum(low + 1, traces.shape[1] - 1)
    p = traces[ids[:,None], low]
    return p + (fractional-low)[...,None] * (traces[ids[:,None],high]-p)


def original_pool(xyz, times, traces, tree, *, sparse_index=None):
    """Expose the original query's eligible coarse neighbors before final deduplication."""
    if len(times) < 3:
        return None
    ts = times[-4:] - times[-1]
    pos = xyz[-4:]
    if len(ts) == 4 and ts[0] < -10:
        ts, pos = ts[1:], pos[1:]
    sparse = ts[0] < -STANDARD_LOOKBACK_S
    if sparse and (sparse_index is None or entry_mode(times) != 'sparse'):
        return None
    if np.min(np.diff(ts)) <= 0:
        return None
    gaps = np.diff(ts)
    vel = np.diff(pos, axis=0) / gaps[:,None]
    if np.linalg.norm(vel[-1,:2]) < .5:
        return None
    axes = external.bases(vel[-1:])[0]
    descriptor = [np.linalg.norm(vel[-1,:2]), vel[-1,2], np.linalg.norm(vel[0,:2]), vel[0,2],
                  (external.unit(vel[-1])-external.unit(vel[0])) @ axes[1] * 3]
    if sparse:
        if sparse_index.traces is not traces:
            raise ValueError('Sparse descriptor index must belong to the supplied bank')
        ids, anchors = sparse_index.nearest(vel)
        # Reject unsupported anchors before sampling, including the unscaled
        # speed estimate. Negative NumPy indices would silently wrap the trace.
        valid = anchors + ts[0] >= 0
        ids, anchors = ids[valid], anchors[valid]
        if not len(ids):
            return None
    else:
        _, near = tree.query(descriptor, k=min(64,tree.n))
        ids, ia = np.divmod(np.atleast_1d(near), len(external.ANCHORS))
        anchors = external.ANCHORS[ia]
    old = sample(traces, ids, anchors[:,None]+ts)
    velocity = np.diff(old,axis=1)/gaps[:,None]
    speed = np.linalg.norm(velocity[:,-1,:2],axis=1)
    stretch = np.clip(np.linalg.norm(vel[-1,:2])/np.maximum(speed,1e-16),.7,1.3)
    duration = (traces.shape[1]-1) * external.DT if sparse else 180.
    ok = (speed>=.5) & (anchors+HORIZON*stretch<=duration) & (anchors+ts[0]*stretch>=0)
    if not ok.any():
        return None
    ids, anchors, stretch = ids[ok], anchors[ok], stretch[ok]
    ref = sample(traces, ids, anchors[:,None]+ts*stretch[:,None])
    rb = external.bases(ref[:,-1]-ref[:,-2])
    shape = (ref-ref[:,-1:]) @ rb.swapaxes(1,2)
    diff = (pos-pos[-1]) @ axes.T - shape
    speed_err = np.linalg.norm(np.linalg.norm(vel,axis=1)-np.linalg.norm(np.diff(ref,axis=1)/gaps[:,None],axis=2),axis=1)
    cost = speed_err/5 + np.sqrt(np.mean(diff**2,axis=(1,2)))/8
    return dict(ids=ids, anchors=anchors, stretch=stretch, rb=rb, axes=axes, cost=cost, pos=pos[-1])


def choose(pool, score, k):
    order = np.lexsort((pool['anchors'],pool['ids'],score))
    selected, used = [],set()
    for i in order:
        fid = pool['ids'][i]
        if fid not in used:
            selected.append(i)
            used.add(fid)
            if len(selected) == k:
                break
    return np.asarray(selected,dtype=int)


def packets(pool, ix, traces):
    ids = pool['ids'][ix]
    anchors, stretch = pool['anchors'][ix], pool['stretch'][ix]
    future = sample(traces, ids, anchors[:,None]+external.GRID*stretch[:,None])
    paths = (future-future[:,:1]) @ pool['rb'][ix].swapaxes(1,2) @ pool['axes'] + pool['pos']
    return dict(paths=paths,costs=pool['cost'][ix],flight_ids=ids,anchors=anchors,stretches=stretch)


class TurnIndex:
    def __init__(self, traces):
        self.traces = traces

    @lru_cache(maxsize=16384)
    def geometry(self, fid):
        stride = int(round(GRID_STEP/external.DT))
        xy = self.traces[fid,::stride,:2].astype(float)
        chord = int(round(HALF_CHORD/GRID_STEP))
        arc = np.r_[0., np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()]
        incoming = xy[chord:-chord]-xy[:-2*chord]
        outgoing = xy[2*chord:]-xy[chord:-chord]
        cross = incoming[:,0]*outgoing[:,1]-incoming[:,1]*outgoing[:,0]
        change = np.arctan2(cross, (incoming*outgoing).sum(axis=1))
        good = ((abs(change)>=np.deg2rad(40)) & (np.linalg.norm(incoming,axis=1)>=.5*HALF_CHORD)
                & (np.linalg.norm(outgoing,axis=1)>=.5*HALF_CHORD))
        state = np.where(good,np.sign(change),0)
        starts = np.flatnonzero((state!=0) & (state!=np.r_[0,state[:-1]]))
        ends = np.flatnonzero((state!=0) & (state!=np.r_[state[1:],0]))
        peak = np.array([lo+abs(change[lo:hi+1]).argmax() for lo,hi in zip(starts,ends,strict=True)],int)
        corner_indices = peak+chord
        return GRID_STEP*corner_indices, change[peak], arc

    def discrepancy(self, fid, anchor, stretch, phase):
        times, angles, arc = self.geometry(int(fid))
        j = times.searchsorted(anchor, side='left')
        eta = min(float(phase['tturn']),HORIZON)
        dphase, dangle = .5,.5
        if j < len(times):
            donor_eta = min((times[j]-anchor)/stretch,HORIZON)
            dt = abs(eta-donor_eta)/HORIZON
            dangle = abs(np.arctan2(np.sin(angles[j]-phase['turn']),np.cos(angles[j]-phase['turn'])))/np.pi
            if j>0:
                first, now, last = np.rint(np.array([times[j-1],anchor,times[j]])/GRID_STEP).astype(int)
                length = arc[last]-arc[first]
                if length>0:
                    dphase = abs(phase['leg_progress'] - (arc[now]-arc[first])/length)
        elif anchor+HORIZON*stretch+HALF_CHORD<=180:
            dt = (HORIZON-eta)/HORIZON
        else:
            dt = .5
        return (dt+dphase+dangle*(1-eta/HORIZON))/3


def flight(source, traces, tree, turn_index):
    from lap_phase import phase_features
    with np.load(source) as z:
        library = {k:z[k].copy() for k in FIELDS}
        xyz, t, prefix, sha = z['paid_xyz'], z['t'], z['prefix'], str(z['paid_sha256'])
    phases = phase_features(xyz,t)
    assert len(phases)==len(t)
    supported, changed, reordered = [np.zeros(len(t),bool) for _ in range(3)]
    overlap=np.zeros(len(t),int)
    feats={k:np.full(len(t),np.nan) for k in ('tturn','since_turn','turn','leg_progress','progress')}
    for i, phase in enumerate(phases):
        pool=original_pool(xyz[:i+1],t[:i+1],traces,tree)
        count=int(library['count'][i])
        if phase is not None:
            supported[i]=True
            for k in feats:
                feats[k][i]=phase[k]
        if pool is None:
            assert count==0
            continue
        original=choose(pool,pool['cost'],external.K)
        assert len(original)==count
        for k,v in packets(pool,original,traces).items():
            np.testing.assert_array_equal(v,library[k][i,:count])
        overlap[i]=count
        if phase is None:
            continue
        d=np.array([turn_index.discrepancy(fid,a,s,phase) for fid,a,s in
                    zip(pool['ids'],pool['anchors'],pool['stretch'],strict=True)])
        selected=choose(pool,pool['cost']+d,external.K)
        assert len(selected)==count
        original_keys=set(zip(pool['ids'][original],pool['anchors'][original]))
        new_keys=set(zip(pool['ids'][selected],pool['anchors'][selected]))
        overlap[i]=len(original_keys & new_keys)
        changed[i]=original_keys!=new_keys
        reordered[i]=not np.array_equal(original,selected)
        for k,v in packets(pool,selected,traces).items():
            library[k][i,:count]=v
    out=DEST/source.name
    temp=out.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**library,**feats,t=t,prefix=prefix,paid_sha256=sha,
                        phase_supported=supported,changed=changed,reordered=reordered,shared_anchors=overlap)
    temp.replace(out)
    return dict(flight=source.stem,issues=len(t),available=int((library['count']>0).sum()),phase=int(supported.sum()),
                active=int((supported & (library['count']>0)).sum()),changed=int(changed.sum()),
                order_only=int((reordered & ~changed).sum()))


def main():
    import lap_phase
    DEST.mkdir(parents=True,exist_ok=True)
    sources=sorted(INPUTS.glob('*.npz'))
    assert len(sources)==59
    traces,tree=external.bank()
    turns=TurnIndex(traces)
    stats=[]
    for source in sources:
        stats.append(flight(source,traces,tree,turns))
    result=HERE/'retrieval_audit.csv'
    with result.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    print({k:sum(r[k] for r in stats) for k in stats[0] if k!='flight'})
    for source in (Path(__file__),Path(lap_phase.__file__),HERE/'retrieval_protocol.md'):
        print(source.name,hashlib.sha256(source.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
