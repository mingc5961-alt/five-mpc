"""180 s fixed-paid-schedule service with the original TDMA ledger and true radio.

All aircraft are backlogged and compete for the published round-robin slots.
The action for an aircraft is its last paid full-center beam, 32x32 array, and
the supplied deadline. The same regulator, tuning and timing apply to all arms.
"""
import ast
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK / "twinpilot_geo"))
from pilot_truth import ARCHIVE, ENGINE, SPLITS, GRID, load_paid, load_truth, angles, array_gain
from routeclock.radio import Radio
from scenes import PairedWorld, config


def _read_definitions(path, names, environment):
    """Load exact published pure implementations without importing model training dependencies."""
    tree = ast.parse(path.read_bytes(), str(path))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    assert {node.name for node in tree.body} == set(names)
    exec(compile(tree, str(path), "exec"), environment)


space = dict(np=np, angles=angles, array_gain=array_gain, HS=GRID)
_read_definitions(ENGINE/"refine/network.py", ["Ledger", "interpolate"], space)
_read_definitions(ENGINE/"runtime/fast_ledger.py", ["DeferredLedger"], space)
Ledger = space["DeferredLedger"]


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _environment(split, pair, cohort):
    key = f"{split}-{pair:02d}-{cohort}"
    receipt = json.loads((ARCHIVE/"chronos_dual/prefixes"/key/"receipt.json").read_bytes())
    cache = HERE / "env_cache" / (key + ".npz")
    if cache.exists():
        with np.load(cache) as data:
            pos, sh = data["positions"], data["shadows"]
            if str(data["local_sha"])!=_sha(pos) or str(data["receipt_sha"])!=receipt["physics"]:
                raise ValueError("World cache checksum mismatch")
    else:
        replay = PairedWorld(receipt["seed"], cohort, SPLITS[split])
        pos, sh = np.asarray(replay.positions), np.asarray(replay.shadows)
        paid=load_paid(split,pair,cohort)
        true_cache,_=load_truth(split,pair,cohort,paid)
        # Libm on Windows and Linux produces ULP differences in the flight path.
        # Check raw paid measurements and the whole previously verified dense truth at
        # all five distinguishing horizons, while the shadow series is byte-identical.
        measured=max(np.abs(replay.observe(uid,obs.t).raw-obs.raw).max() for uid,obs,*_ in paid)
        t=np.array([r[1].t for r in paid])[:,None]+np.array([0.,2.,3.,5.,10.])
        u=np.array([r[0] for r in paid])[:,None]
        idx=np.floor(t/replay.dt).astype(int); frac=(t/replay.dt-idx)[...,None]
        traced=(1-frac)*pos[u,idx]+frac*pos[u,idx+1]
        delta=np.abs(traced-true_cache[:,[0,100,150,250,500]]).max()
        if measured>1e-7 or delta>1e-7:
            raise ValueError(f"Truth replay mismatch {key}, paid={measured}, path={delta}")
    if _sha(sh) != receipt["shadows"]:
        raise ValueError(f"{key} does not match the published shadow realization")
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True)
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as stream:
            np.savez(stream,positions=pos,shadows=sh,local_sha=_sha(pos),receipt_sha=receipt["physics"],
                     max_paid_delta=measured,max_truth_delta=delta)
        os.replace(tmp, cache)
    cfg = config()
    return cfg,SimpleNamespace(n=16, positions=pos, shadows=sh, dt=cfg["simulation"]["truth_step_s"])


_cached_env = lru_cache(maxsize=8)(_environment)


def evaluate(split,pair,cohort,paid,full_centers,holds_by_arm):
    """Return {arm: metrics} on all ~800 chronological E1 paid records of one world."""
    cfg,world = _cached_env(split,pair,cohort)
    sim = cfg["simulation"]
    duration = sim["service_s"]
    cost, rho = sim["observation_cost_s"], sim["sensing_budget"]
    centers = np.asarray(full_centers)
    assert centers.shape == (len(paid),len(GRID),3) and np.isfinite(centers).all()
    for i,row in enumerate(paid):
        np.testing.assert_allclose(centers[i,0],row[1].position,rtol=0,atol=1e-9)
    # Match release src/service.py::Engine rather than change the MCS operating point.
    radio = Radio(cfg)
    radio.threshold -= 5.
    out = {}
    for arm,holds in holds_by_arm.items():
        holds = np.asarray(holds)
        if not (holds.shape == (len(paid),) and np.isfinite(holds).all() and
                np.all((holds>=0) & (holds<=GRID[-1]+1e-10))):
            raise ValueError(f"Invalid 0..10 s full paid-issuance schedule for {arm}")
        ledger = Ledger(cfg,world,radio,0,duration)
        states = [SimpleNamespace(origin=0., action=None, center=None) for _ in range(world.n)]
        now = 0.
        for ix,(uid,obs,*_) in enumerate(paid):
            end = float(obs.t)
            start = end-cost
            if start<now-1e-9 or end>duration+1e-9:
                raise ValueError("Overlapping or out-of-range paid time")
            ledger.advance(now,max(start,now),states,False)
            ledger.advance(max(start,now),end,states,True)
            states[uid] = SimpleNamespace(origin=end,center=centers[ix],
                action=SimpleNamespace(interval=holds[ix],pair=(32,32)))
            now = end
        ledger.advance(now,duration,states,False)
        result = ledger.result(cost,rho)
        sensing,switch,data,idle = result["ledger_s"]
        assert abs(sensing-cost*len(paid))<1e-8 and abs(sensing+switch+data+idle-duration)<1e-6
        failed_while_tx = max(0.,data-result["narrow_good_data_s"])
        out[arm] = dict(net_mbps=result["G_mbps"], delivered_gbit=sum(result["bits"])/1e9,
                        fixes=len(paid),sensing_s=sensing,switch_s=switch,data_s=data,idle_s=idle,
                        tx_loss_above3db_s=failed_while_tx,link_risk_incl_unavailable=result["R"],
                        tx_loss_above3db_pct=100*failed_while_tx/data if data else 0.)
    return out


if __name__=="__main__":
    if sys.argv[1:2]==["prepare"]:
        pair=int(sys.argv[2]); cohort=sys.argv[3]
        _cached_env("confirm",pair,cohort)
        print("Verified physics and shadows",pair,cohort)
    else:
        paid=load_paid("confirm",24,"M8")
        center=np.stack([r[3] for r in paid])
        n=len(paid)
        result=evaluate("confirm",24,"M8",paid, center,
                        {"closed":np.zeros(n),"one":np.ones(n),"max":np.full(n,10.)})
        assert result["closed"]["net_mbps"]==result["closed"]["data_s"]==0.
        assert result["max"]["net_mbps"]>result["one"]["net_mbps"]>0.
        assert result["max"]["data_s"]>result["one"]["data_s"] and result["max"]["idle_s"]<result["one"]["idle_s"]
        print(json.dumps(result,indent=2))
