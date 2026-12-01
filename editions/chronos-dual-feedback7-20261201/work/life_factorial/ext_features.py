"""Issue-time survival evidence from complete 20 ms independent donor trajectories."""
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "raw180"
sys.path.insert(0, str(RAW))
import external
import score180


FIELDS = (
    "has_external", "candidate_q10_s", "candidate_mean_life_s",
    "candidate_survives_1s", "candidate_survives_2s", "candidate_survives_3s",
    "candidate_survives_5s",
)
AGES = np.array([1., 2., 3., 5.])


@lru_cache(maxsize=1)
def _bank():
    return np.load(external.BANK/"coordinates.npy", mmap_mode="r", allow_pickle=False)


def _in_query_frame(ids, anchors, stretches, knots):
    """Apply the archived query rotation/translation to the original dense bank path."""
    bank = _bank()
    t = (anchors[:, None] + stretches[:, None]*score180.PROBES)/external.DT
    low = t.astype(int)
    high = np.minimum(low + 1, bank.shape[1]-1)
    a = bank[ids[:, None], low]
    xyz = a + (t-low)[..., None]*(bank[ids[:, None], high]-a)
    offsets = xyz-xyz[:, :1]
    # The retrieval uses a planar rotation and translation. Recover that rotation
    # exactly from the archived 21 matched knots; use their displacement energy
    # so that a stop or a reversal at one knot cannot make the angle ambiguous.
    source = offsets[:, ::25, :2]
    target = knots[:, :, :2]-knots[:, :1, :2]
    dot = (source*target).sum(axis=(1,2))
    cross = (source[:,:,0]*target[:,:,1]-source[:,:,1]*target[:,:,0]).sum(axis=1)
    yaw = np.arctan2(cross,dot)
    cos, sin = np.cos(yaw)[:,None], np.sin(yaw)[:,None]
    x, y = offsets[:,:,0].copy(), offsets[:,:,1].copy()
    offsets[:,:,0] = cos*x-sin*y
    offsets[:,:,1] = sin*x+cos*y
    aligned = offsets+knots[:, :1]
    if not np.allclose(aligned[:,::25],knots,rtol=0,atol=1e-7):
        raise ValueError("Dense donor does not match the cached retrieved continuation")
    return aligned


def extract(center, lib, events):
    """Summarize the full set of donor crossings. Inputs never include live truth."""
    center = score180._check_center(center)
    events = np.asarray(events, dtype=int)
    if events.shape != (len(center),):
        raise ValueError("One issuance per frozen center is required")
    count = np.asarray(lib["count"])[events]
    slots = np.asarray(lib["flight_ids"])[events]
    valid = slots >= 0
    if not np.array_equal(valid.sum(1),count):
        raise ValueError("Invalid donor-bank coverage")
    i, j = np.nonzero(valid)
    features = np.zeros((len(center),len(FIELDS)))
    if not len(i):
        return features
    pointing = score180.angles(score180._dense(center))
    costs = np.asarray(lib["costs"])[events]
    ids = slots[i,j]
    anchors = np.asarray(lib["anchors"])[events[i],j]
    stretches = np.asarray(lib["stretches"])[events[i],j]
    knots = np.asarray(lib["paths"])[events[i],j]
    if not np.allclose(center[i,0],knots[:,0],rtol=0,atol=1e-7):
        raise ValueError("Inconsistent paid anchor for center and retrieval")
    life = np.zeros(slots.shape)
    for first in range(0,len(i),96):
        sl = slice(first,first+96)
        dense = _in_query_frame(ids[sl],anchors[sl],stretches[sl],knots[sl])
        gain = score180.array_gain(pointing[i[sl]],score180.angles(dense),score180.PAIR)
        loss = 10*np.log10(np.prod(score180.PAIR)/gain)
        life[i[sl],j[sl]] = score180._lifetimes(loss)
    for k in np.flatnonzero(count):
        v = life[k,valid[k]]
        cost = costs[k,valid[k]]
        weights = np.exp(cost.min()-cost)
        weights /= weights.sum()
        order = np.argsort(v)
        lower = v[order[np.searchsorted(np.cumsum(weights[order]),.1)]]
        features[k] = np.r_[1.,lower,weights@v,weights@(v[:,None]>=AGES)]
    return features
