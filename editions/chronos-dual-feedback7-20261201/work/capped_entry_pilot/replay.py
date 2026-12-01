"""Paired retrospective on the frozen AMOVFLY flights. No training or backbone inference."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "unified_dual"))
import budget_eval as be
import center_router
from dual_router import apply_authorized_long


METRICS = ("position_m", "position_m_3s", "angle_deg", "life_s", "beam_pass_pct")
ARMS = {
    "legacy": (False, "legacy"),
    "feedback_only": (False, "paid_sparse_v1"),
    "entry_only": (True, "legacy"),
    "both": (True, "paid_sparse_v1"),
}


def fingerprint(lib, row):
    size = int(lib["count"][row])
    h = hashlib.sha256()
    for col in ("flight_ids", "anchors", "stretches", "costs", "paths"):
        h.update(np.ascontiguousarray(lib[col][row, :size]).tobytes())
    return h.hexdigest()


def audit_library(lib, points):
    for i, size in enumerate(lib["count"]):
        assert 0 <= size <= 8
        ids = lib["flight_ids"][i, :size]
        assert len(np.unique(ids)) == size and np.all((ids >= 0) & (ids < 16384))
        assert np.isfinite(lib["costs"][i, :size]).all()
        np.testing.assert_array_equal(lib["paths"][i, :size, 0], np.tile(points[i], (size, 1)))


def replay_flight(w, sparse_index, audit_dense):
    _, all_paid, all_truth = be.bn.fr.load_flight(w)
    ix = be.bn.thin(all_paid, 2)
    rows = be.restricted(all_paid, ix)
    truth = all_truth[ix]
    points = np.stack([r[1].position for r in rows])
    times = np.array([r[1].t for r in rows])
    assert len(rows) == 25 and np.allclose(np.diff(times), 7.)
    _, original, _ = be.bn.cr.evidence(rows)
    assert (original["count"] == 0).all()
    users = [np.arange(len(times))]
    libs, _ = be.sim.libraries(times, points, users, original, sparse_index=sparse_index)
    short, long = libs["short"], libs["long"]
    for lib in (short, long):
        audit_library(lib, points)
        assert (lib["count"][:2] == 0).all()
    if audit_dense:
        for stride in (1, 4):
            subset = be.bn.thin(all_paid, stride)
            panel = be.restricted(all_paid, subset)
            t = np.array([r[1].t for r in panel])
            pts = np.stack([r[1].position for r in panel])
            _, plain, _ = be.bn.cr.evidence(panel)
            u = [np.arange(len(t))]
            old, _ = be.sim.libraries(t, pts, u, plain)
            new, _ = be.sim.libraries(t, pts, u, plain, sparse_index=sparse_index)
            for name in ("short", "long"):
                for col in (*be.sim.source.FIELDS, "count"):
                    np.testing.assert_array_equal(old[name][col], new[name][col])
            if stride == 4:
                assert (new["short"]["count"] == 0).all() and (new["long"]["count"] == 0).all()
    manifest = {
        "flight": w["flight_id"], "date": w["session"].split()[0],
        "ordinal": np.arange(1, len(rows)+1), "time_s": times,
    }
    candidates = pd.DataFrame({**manifest, "short_n": short["count"], "long_n": long["count"],
                               "short_hash": [fingerprint(short, i) for i in range(len(rows))],
                               "long_hash": [fingerprint(long, i) for i in range(len(rows))]})
    out = []
    with np.load(be.bn.CACHE / (w["flight_id"] + "-2.npz")) as cached:
        np.testing.assert_array_equal(cached["t"], times)
        np.testing.assert_array_equal(cached["index"], ix)
        for b in ("raw", "tuned"):
            native, tube = cached[b+"_c"], cached[b+"_w"]
            e_weights, _, l_weights, cfg = be.bn.cr._weights(b)
            mask = np.ones(len(rows), bool)
            memory = be.sim.memory
            l_inputs = memory.local_inputs(rows, native, mask)
            local = memory.local_predict(native, l_inputs, l_weights, cfg["L"])
            def external_center(lib):
                inputs = memory.external_inputs(native, tube, lib, mask)
                delta, _, _, _ = memory.combine(e_weights, inputs)
                return native + delta
            ext_short = external_center(short)
            ext_long = external_center(long)
            for arm, (use_ext, feedback) in ARMS.items():
                es = ext_short if use_ext else native
                el = ext_long if use_ext else native
                ctr, diag = center_router.route_centers(times, points, native, es, local, feedback_mode=feedback)
                actions = diag["choice"]
                centers = apply_authorized_long(ctr, actions, native, local, es, el)
                if arm == "legacy":
                    np.testing.assert_array_equal(centers, native)
                metric = be.score180.geometry(centers, truth)
                out.append(pd.DataFrame({**manifest, "backbone": b, "arm": arm, "choice": actions,
                                         **{k: metric[k] for k in METRICS}}))
    return pd.concat(out, ignore_index=True), candidates


def summarize(events):
    summary = []
    comparisons = []
    for name, panel in (("all25", events), ("common13", events[events.ordinal % 2 == 1])):
        by = ["backbone","arm"]
        for (b, arm), d in panel.groupby(by):
            counts = d["choice"].value_counts()
            row = dict(panel=name, backbone=b, arm=arm, n=len(d),
                       **{k:int(counts.get(k,0)) for k in ("native","local","external")})
            row.update(d[list(METRICS)].mean().to_dict())
            summary.append(row)
        for b, bp in panel.groupby("backbone"):
            groups = bp.groupby(["date","flight","arm"])[list(METRICS)].mean().unstack("arm")
            for target, ref in (("feedback_only","legacy"),("entry_only","legacy"),("both","legacy"),
                                ("both","feedback_only"),("both","entry_only")):
                delta = groups.xs(target, axis=1, level="arm") - groups.xs(ref, axis=1, level="arm")
                assert delta.notna().all().all()
                by_date = delta.groupby("date")
                sums = by_date.sum().to_numpy()
                n = by_date.size().to_numpy()
                rng = np.random.default_rng(20261130)
                weights = rng.multinomial(len(n), np.full(len(n),1/len(n)), size=5000)
                boot = (weights @ sums) / (weights @ n)[:, None]
                lo, hi = np.percentile(boot,[2.5,97.5],axis=0)
                for j,k in enumerate(METRICS):
                    comparisons.append(dict(panel=name,backbone=b,arm=target,ref=ref,metric=k,
                                            delta=delta[k].mean(),lo95=lo[j],hi95=hi[j]))
    return pd.DataFrame(summary), pd.DataFrame(comparisons)


def main():
    phase = be.sim.source.phase
    assert phase.STANDARD_LOOKBACK_S == 10 and phase.SPARSE_LOOKBACK_S == 20
    boundary = {}
    for tail, expected in (((0,5,10),"standard"), ((0,7,14),"sparse"),
                           ((0,10,20),"sparse"), ((0,8,20),"sparse"),
                           ((0,10,20.01),"unavailable"), ((0,14,28),"unavailable")):
        got = phase.entry_mode(np.array(tail))
        assert got == expected, (tail, got)
        boundary[str(tail)] = got
    traces, _, _ = be.sim.donor_bank()
    index = phase.SparseCadenceIndex(traces)
    all_events, all_candidates = [], []
    for i, win in enumerate(be.bn.fr.windows()):
        events, candidates = replay_flight(win, index, audit_dense=i == 0)
        all_events.append(events)
        all_candidates.append(candidates)
        if i % 10 == 0:
            print("Completed flights", i+1, flush=True)
    events = pd.concat(all_events, ignore_index=True)
    candidates = pd.concat(all_candidates, ignore_index=True)
    keys = ["flight","ordinal","backbone"]
    previous_archive = HERE.parent/"sparse_gate_feasibility"/"events.csv.gz"
    if previous_archive.exists():
        prev = pd.read_csv(previous_archive)
        p = prev[prev.arm=="repair"].set_index(keys).sort_index()
        q = events[events.arm=="feedback_only"].set_index(keys).sort_index()
        assert p.index.equals(q.index)
        np.testing.assert_array_equal(q.choice=="local", p.select_local)
        for k in METRICS:
            np.testing.assert_allclose(q[k],p[k],atol=1e-11,rtol=0)
    assert len(candidates)==59*25 and len(events)==len(candidates)*2*len(ARMS)
    assert not candidates.duplicated(["flight","ordinal"]).any() and not events.duplicated(keys+["arm"]).any()
    events.to_csv(HERE/"events.csv.gz",index=False)
    candidates.to_csv(HERE/"candidates.csv.gz",index=False)
    summary, contrasts = summarize(events)
    summary.to_csv(HERE/"summary.csv",index=False)
    contrasts.to_csv(HERE/"contrasts.csv",index=False)
    modules = (be.sim, phase, be.sim.source, center_router)
    source_hashes = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules}
    audit = dict(flights=59, dates=events.date.nunique(), threshold_examples=boundary, source_hashes=source_hashes,
                 has_three_fixes=int((candidates.ordinal>=3).sum()), short_positive=int((candidates.short_n>0).sum()),
                 long_positive=int((candidates.long_n>0).sum()),short_eight=int((candidates.short_n==8).sum()),
                 long_eight=int((candidates.long_n==8).sum()),
                 member_and_path_parity_against_legacy_at_stride_1_and_4_all_receipts_first_flight=True)
    (HERE/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(summary.to_string(index=False),flush=True)
    print(audit)


if __name__ == "__main__":
    main()
