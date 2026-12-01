"""Replay four sparse-entry/feedback configurations on eight archived 180 s worlds."""
from pathlib import Path
import json
import os
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
sys.path.insert(0,str(WORK/"unified_dual"))
import budget_eval as be

ARMS = {"legacy":(False,"legacy"),"feedback_only":(False,"paid_sparse_v1"),
        "entry_only":(True,"legacy"),"both":(True,"paid_sparse_v1")}
METRICS = ["position_m","position_m_3s","angle_deg","beam_pass_pct","loss_db","life_s",
           "issued_s","missed_s","unsafe_s","deadline_mae_s"]

def actually_run(pair, scene, sparse_index):
    obs=be.bn.paid_rows(scene,pair)
    indexes=be.bn.thin(obs,2)
    common=np.isin(indexes,be.bn.thin(obs,4))
    rows=be.restricted(obs,indexes)
    t=np.array([row[1].t for row in rows])
    xyz=np.stack([row[1].position for row in rows])
    uid=np.array([row[0] for row in rows])
    users=[np.flatnonzero(uid==u) for u in np.unique(uid)]
    ordinal,fixed=be.sim.features(t,xyz,users)
    # Gate sees only its own chronological paid fixes and frozen forecasters.
    standard,_=be.make_libraries(xyz,t,users)
    extended,_=be.make_libraries(xyz,t,users,sparse_index=sparse_index)
    world=f"{pair}-{scene}"
    ctr={}
    with np.load(be.bn.CACHE/f"{world}-2.npz") as cache:
        for key,data in (("t",t),("index",indexes),("uid",uid)):
            np.testing.assert_array_equal(cache[key],data)
        for b in ("raw","tuned"):
            native=cache[b+"_c"]
            width=cache[b+"_w"]
            act={}
            paths={}
            for arm,(sparse,feedback) in ARMS.items():
                libs=extended if sparse else standard
                paths[arm],act[arm],_=be.routed(rows,native,width,b,libs,users,t,xyz,
                                               feedback_mode=feedback)
            with np.load(be.SAVE/f"{b}-{world}-2.npz") as ref:
                np.testing.assert_array_equal(ref["dual"],paths["legacy"])
                np.testing.assert_array_equal(ref["dual_choice"],act["legacy"])
                np.testing.assert_array_equal(ref["candidate_count"],standard[1]["count"])
            ctr[b]=(width,paths,act)
    truth,_=be.load_truth("confirm",pair,scene,obs)
    truth=truth[indexes]
    kept=(t<=170.+1e-9)
    results=[]
    for b,(width,paths,act) in ctr.items():
        unique,origin,mapping=be.gather(paths)
        parts=[be.score_unique(unique[j:j+64],origin[j:j+64],truth,width,fixed,b)
               for j in range(0,len(origin),64)]
        metrics={k:np.concatenate([v[k] for v in parts]) for k in METRICS}
        for arm,which in mapping.items():
            libs=extended if ARMS[arm][0] else standard
            results.append(pd.DataFrame(dict(world=world,seed_index=pair,scene=scene,
                arm=arm,backbone=b,uid=uid,ordinal=ordinal,t=t,eligible=kept,common=common,
                candidate_count=libs[0]["count"],long_count=libs[1]["count"],action=act[arm],
                **{k:v[which] for k,v in metrics.items()})))
    return pd.concat(results,ignore_index=True)

def summarize(data):
    units=[]
    panels={"all_eligible":data.eligible, "common":data.eligible & data.common}
    for panel,mask in panels.items():
        for (world,scene,b,arm),g in data[mask].groupby(["world","scene","backbone","arm"]):
            counts=g.action.value_counts()
            stats=dict(panel=panel,world=world,scene=scene,backbone=b,arm=arm,n=len(g),
                supported=(g.candidate_count>0).sum(), native=counts.get("native",0),
                local=counts.get("local",0),external=counts.get("external",0))
            stats.update(g[METRICS].mean().to_dict())
            units.append(stats)
    units=pd.DataFrame(units)
    units.to_csv(HERE/"worlds.csv",index=False)
    keys=["panel","scene","backbone","arm"]
    grouped=units.groupby(keys)
    summary=grouped[METRICS].mean().join(grouped[["n","native","local","external","supported"]].sum())
    summary.to_csv(HERE/"summary.csv")
    comparisons=[]
    for (panel,scene,b),g in units.groupby(keys[:-1]):
        p=g.pivot(index="world",columns="arm",values=METRICS)
        for target,ref in (("feedback_only","legacy"),("entry_only","legacy"),("both","legacy"),
                           ("both","feedback_only"),("both","entry_only")):
            delta=p.xs(target,level=1,axis=1)-p.xs(ref,level=1,axis=1)
            for metric in METRICS:
                v=delta[metric].to_numpy()
                comparisons.append(dict(panel=panel,scene=scene,backbone=b,arm=target,
                    ref=ref,metric=metric,mean=v.mean(),min_world=v.min(),max_world=v.max(),
                    negative=(v<0).sum(),positive=(v>0).sum(),world_count=len(v)))
    pd.DataFrame(comparisons).to_csv(HERE/"contrasts.csv",index=False)
    return summary

if __name__=="__main__":
    start=time.monotonic()
    idx=be.capped_donor_index()
    frames=[]
    for pair in range(24,28):
        for scene in ("R16","M8"):
            frame=actually_run(pair,scene,idx)
            frames.append(frame)
            print(pair,scene,len(frame),f"{time.monotonic()-start:.1f} s",flush=True)
    data=pd.concat(frames,ignore_index=True)
    assert not data.duplicated(["world","backbone","arm","uid","ordinal"]).any()
    data.to_csv(HERE/"events.csv.gz",index=False)
    result=summarize(data)
    print(result.loc["all_eligible"][["position_m","angle_deg","life_s","beam_pass_pct"]].round(3).to_string(),flush=True)
