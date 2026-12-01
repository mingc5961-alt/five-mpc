"""Check the public paid-prefix entry point on one archived AMOVFLY sortie."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'unified_dual'))
import budget_eval as be


def check():
    flight = be.bn.fr.windows()[0]
    fid = flight['flight_id']
    _, paid, truth = be.bn.fr.load_flight(flight)
    indexes = be.bn.thin(paid, 2)
    rows = be.restricted(paid, indexes)
    reference = pd.read_csv(HERE / 'events.csv.gz')
    with np.load(be.bn.CACHE / f'{fid}-2.npz') as cached:
        for backbone in ('raw', 'tuned'):
            native, width = cached[backbone+'_c'], cached[backbone+'_w']
            forecast, choice, _, libs, _ = be.predict_dual(rows, native, width, backbone)
            selected = reference[(reference.flight==fid) & (reference.arm=='feedback_only') &
                                 (reference.backbone==backbone)].sort_values('ordinal')
            np.testing.assert_array_equal(choice, selected.choice)
            metric = be.score180.geometry(forecast, truth[indexes])
            np.testing.assert_allclose(metric['position_m'], selected.position_m, rtol=0, atol=1e-11)
            # Truncate the history and check the last available decision against the full replay.
            n = 11
            short, act, _, short_libs, _ = be.predict_dual(rows[:n],native[:n],width[:n],backbone)
            np.testing.assert_array_equal(short, forecast[:n])
            np.testing.assert_array_equal(act, choice[:n])
            for left, right in zip(libs, short_libs, strict=True):
                np.testing.assert_array_equal(left['count'][:n], right['count'])

    # Paid fixes from the original real telemetry, sampled at the stated spacing.
    for cadence in (3.5, 7., 10.):
        _, panel, _ = be.bn.fr.load_flight(flight, cadence_s=cadence)
        xyz = np.stack([p[1].position for p in panel])
        times = np.array([p[1].t for p in panel])
        libs, _ = be.make_libraries(xyz,times,[np.arange(len(times))])
        counts = (libs[0]['count'] > 0).sum()
        if cadence == 3.5:
            assert counts > 0
        else:
            assert counts == 0
        print(f'{fid}: cadence={cadence:g}, three-point span={2*cadence:g}, '
              f'short-bank availability={counts}/{len(panel)}')
    print('Matched public replay and prefix truncation for both backbones.')


if __name__ == '__main__':
    check()
