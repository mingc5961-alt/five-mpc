"""Regression controls on the frozen AMOVFLY telemetry at 3.5 and 14 seconds."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'unified_dual'))
import budget_eval as be


def verify(win, stride):
    _, paid, truth = be.bn.fr.load_flight(win)
    keep = be.bn.thin(paid, stride)
    rows = be.restricted(paid, keep)
    t = np.array([r[1].t for r in rows])
    xyz = np.stack([r[1].position for r in rows])
    users = [np.arange(len(t))]
    fid = win['flight_id']
    original, _ = be.make_libraries(xyz, t, users)
    modified, _ = be.make_libraries(xyz, t, users, sparse_index=be.capped_donor_index())
    for old, new in zip(original, modified, strict=True):
        for name in old:
            np.testing.assert_array_equal(new[name], old[name])
    if stride == 4:
        assert np.all(modified[0]['count'] == 0)
    _, features = be.sim.features(t, xyz, users)
    result = []
    for b in ('raw', 'tuned'):
        if stride == 1:
            native, tube, gold, gold_choice, *_ = be.dense('field', fid, b, t)
        else:
            with np.load(be.bn.CACHE / f'{fid}-{stride}.npz') as data:
                np.testing.assert_array_equal(data['t'], t)
                np.testing.assert_array_equal(data['index'], keep)
                native, tube = data[b+'_c'], data[b+'_w']
            gold, gold_choice = native, np.full(len(t), 'native')
        old, original_choice, _ = be.routed(rows, native, tube, b, original, users, t, xyz, feedback_mode='legacy')
        both, modified_choice, _ = be.routed(rows, native, tube, b, modified, users, t, xyz,
                                              feedback_mode='paid_sparse_v1')
        np.testing.assert_array_equal(old, both)
        np.testing.assert_array_equal(original_choice, modified_choice)
        np.testing.assert_array_equal(original_choice, gold_choice)
        np.testing.assert_allclose(old, gold, rtol=0, atol=1e-9)
        metrics = be.sim.score.score_unique(old, np.arange(len(t)), truth[keep], tube, features, b)
        result.append(dict(flight=fid, cadence_s=3.5*stride, backbone=b, issues=len(t),
                           matching_decisions=len(t), max_coordinate_delta_m=float(abs(old-both).max()),
                           three_directions=int((modified[0]['count']>0).sum()),
                           **{m:float(arr.mean()) for m,arr in metrics.items()}))
    return result


if __name__ == '__main__':
    output = []
    flights = be.bn.fr.windows()
    for i, win in enumerate(flights):
        for stride in (1, 4):
            output.extend(verify(win, stride))
        if i % 10 == 0:
            print('Control flights complete', i+1, '/', len(flights), flush=True)
    df = pd.DataFrame(output)
    assert len(df)==59*4 and not df.duplicated(['flight','cadence_s','backbone']).any()
    df.to_csv(HERE / 'control_flights.csv', index=False)
    totals = df.groupby(['cadence_s','backbone']).matching_decisions.sum()
    print(json.dumps({str(k):int(v) for k,v in totals.items()}), flush=True)
