"""Cross-check archived baseline scores and stratify the mixed fleet by its recorded membership."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
WORK=HERE.parents[1]
METRICS=["position_m","position_m_3s","angle_deg","beam_pass_pct","life_s","issued_s","missed_s","unsafe_s","deadline_mae_s"]

def run():
    tab=pd.read_csv(HERE/"events.csv.gz")
    u=pd.read_csv(HERE/"worlds.csv")
    archived=pd.read_csv(WORK/"unified_dual/budget_ablation_units.csv")
    arch=archived.query("domain in ['R16','M8'] and arm=='dual' and stride==2 and panel in ['all_eligible_issues','common_issue']").copy()
    arch["panel"]=arch.panel.map(dict(all_eligible_issues="all_eligible",common_issue="common"))
    cols=["panel","world","backbone"]
    left=u[u.arm=="legacy"].set_index(cols).sort_index()
    right=arch.rename(columns={"unit":"world"}).set_index(cols).sort_index()
    assert left.index.equals(right.index)
    np.testing.assert_allclose(left[METRICS],right[METRICS],rtol=0,atol=1.e-10)
    subsets=[]
    for w,frame in tab[tab.scene=="M8"].groupby("world"):
        pair=int(w.split("-")[0])
        receipt=WORK/f"nov29_cagent/chronos_dual/prefixes/confirm-{pair:02d}-M8/receipt.json"
        shared=json.loads(receipt.read_bytes())["shared"]
        assert len(set(shared))==8
        f=frame[frame.eligible].copy()
        f["stratum"]=np.where(f.uid.isin(shared),"regular","random")
        for (s,b,a),g in f.groupby(["stratum","backbone","arm"]):
            subsets.append(dict(world=w,scene="M8",stratum=s,backbone=b,arm=a,n=len(g),
                             external=(g.action=="external").sum(),**g[METRICS].mean().to_dict()))
    world=pd.DataFrame(subsets)
    world.to_csv(HERE/"mixed_by_world.csv",index=False)
    by=world.groupby(["stratum","backbone","arm"])
    out=by[METRICS].mean().join(by[["n","external"]].sum())
    out.to_csv(HERE/"mixed_strata.csv")
    print("Legacy four-arm replay matches stored means independently for",len(left),"panels; all 8 worlds included.")

if __name__=="__main__":
    run()
