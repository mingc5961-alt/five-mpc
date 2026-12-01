"""Paid-endpoint feedback from earlier same-direction visits of the same aircraft."""
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORK / 'twinpilot'))
import pilot
from routeclock.geometry import angles
from routeclock.radio import array_gain

HORIZONS = np.array([1., 2., 3., 5., 8.])
FEATURE_NAMES = ['old_donor_windows'] + [f'old_paid_margin_{int(h)}s' for h in HORIZONS]


def _receipts(times, points, covariance, centers):
    """Each signed outcome is for one paid point, never for an unobserved interval."""
    n = len(times)
    starts, ends = np.nonzero((times[None, :] > times[:, None]) &
                              (times[None, :] <= times[:, None] + 10.))
    age = times[ends] - times[starts]
    low = np.minimum((age * 2).astype(int), 19)
    frac = (age * 2 - low)[:, None]
    steer = angles(centers[starts, low] * (1-frac) + centers[starts, low+1] * frac)

    # Positive-weight, symmetric cubature with the paid observation's own covariance.
    # The point mass is 1/4, each of six axial displacements has weight 1/8.
    eigval, eigvec = np.linalg.eigh(covariance)
    directions = 2 * (eigvec * np.sqrt(np.maximum(eigval, 0))[:, None, :]).transpose(0, 2, 1)
    cloud = points[:, None] + np.concatenate([np.zeros((n,1,3)), directions, -directions], axis=1)
    gain = array_gain(steer[:, None], angles(cloud[ends]), (32,32))
    good = gain >= 1024 * 10**(-.3)
    signed = 2 * (good[:,0] * .25 + good[:,1:].sum(1) * .125) - 1

    # Spread observed ages over neighboring target horizons. Shrinking the transfer
    # toward zero prevents a lone distant observation becoming strong evidence.
    kernel = np.exp(-abs(age[:,None] - HORIZONS) / 1.25)
    score = np.zeros((n, len(HORIZONS)))
    support = np.zeros_like(score)
    np.add.at(score, starts, kernel * signed[:,None])
    np.add.at(support, starts, kernel)
    endpoint_sets = [set() for _ in range(n)]
    for a,b in zip(starts,ends):
        endpoint_sets[a].add(b)
    return score, support, endpoint_sets


def _replay_track(observations, centers, queries):
    n = len(observations)
    hist = []
    lap = pilot.Lap()
    for obs,center in zip(observations,centers,strict=True):
        pilot.append_fix(hist,lap,obs,center)
    times = np.array([f.t for f in hist])
    points = np.stack([f.pos for f in hist])
    heading = np.stack([f.heading for f in hist])
    laps = np.array([f.lap for f in hist])
    valid = np.array([f.motion is not None for f in hist])
    cov = np.stack([obs.covariance for obs in observations])
    score, support, ends = _receipts(times, points, cov, centers)
    out = np.zeros((len(queries),len(FEATURE_NAMES)))
    for row,q in enumerate(queries):
        if not valid[q] or q<4:
            continue
        start = times[q-3]
        dist = np.linalg.norm(points[:q] - points[q], axis=1)
        cos = (heading[:q] @ heading[q]).clip(-1.,1.)
        legal = valid[:q] & (times[:q]+10 < start) & (dist <= 20.) & (cos >= np.cos(np.pi/6))
        scores = {}
        for j in np.flatnonzero(legal):
            if not ends[j]:
                continue
            if laps[j] == laps[q] and not np.any(np.linalg.norm(points[j+1:q]-points[j],axis=1)>30.):
                continue
            scores[j] = np.exp(-.5*((dist[j]/12.)**2+(np.arccos(cos[j])/np.deg2rad(20.))**2))
        # Same paid endpoint cannot vote twice via overlapping prediction windows.
        selected=pilot.select(scores,ends)
        if selected:
            idx=np.array(list(selected))
            w=np.array(list(selected.values()))[:,None]
            assert all(times[max(ends[j])]<start for j in idx)
            out[row,0] = len(idx)
            out[row,1:] = (w*score[idx]).sum(0)/(1.+(w*support[idx]).sum(0))
    return out


def extract(paid, full_centers, events):
    """Outputs follow events order. Column zero is the number of legal donor windows.

    Positive signed margins mean paid endpoints support the old issued beams at the
    corresponding ages, negative values indicate observed misalignment. All columns
    are zero without a legally settled earlier visit. full_centers must contain the
    actual issued FULL center for *every* paid prefix.
    """
    ids=np.asarray(events,dtype=int)
    centers=np.asarray(full_centers)
    if centers.shape!=(len(paid),21,3) or not np.isfinite(centers).all():
        raise ValueError('expected full finite issued centers on the 0.5 second grid')
    if ids.ndim!=1 or (ids<0).any() or (ids>=len(paid)).any():
        raise ValueError('invalid event indexes')
    users=np.array([p[0] for p in paid])
    out=np.zeros((len(ids),len(FEATURE_NAMES)))
    for user in np.unique(users[ids]):
        target=np.flatnonzero(users[ids]==user)
        indices=np.flatnonzero(users==user)
        loc=np.searchsorted(indices,ids[target])
        # Only observations through this aircraft's last query are needed.
        indices=indices[:loc.max()+1]
        out[target]=_replay_track([paid[i][1] for i in indices],centers[indices],loc)
    return out
