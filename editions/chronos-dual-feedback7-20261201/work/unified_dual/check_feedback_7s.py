"""Check the current controller against paired archived real-flight experiments."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import budget_eval as be


def check():
    archive = be.WORK / 'cap20_verify'
    records = []
    for interval, directory, reference in ((7, 'seven', 'feedback_only'), (10, 'ten', 'legacy')):
        saved = pd.read_csv(archive / directory / 'events.csv.gz')
        saved = saved[saved.arm == reference]
        for (flight, backbone), events in saved.groupby(['flight', 'backbone']):
            events = events.sort_values('ordinal')
            cache = (be.bn.CACHE / f'{flight}-2.npz' if interval == 7
                     else archive / directory / 'native' / f'{flight}.npz')
            with np.load(cache) as data:
                times = data['t']
                native, width = data[backbone + '_c'], data[backbone + '_w']
            np.testing.assert_allclose(np.diff(times), interval)
            paid = [(0, SimpleNamespace(t=t, position=p)) for t, p in zip(times, native[:, 0])]
            path, choice, _, libs, _ = be.predict_dual(paid, native, width, backbone)
            assert all(not lib['count'].any() for lib in libs)
            np.testing.assert_array_equal(choice, events.choice)
            if interval == 10:
                np.testing.assert_array_equal(path, native)
            else:
                xyz = native[:, 0]
                prior, _, _ = be.routed(paid, native, width, backbone, libs,
                                        [np.arange(len(paid))], times, xyz,
                                        feedback_mode='paid_sparse_v1')
                np.testing.assert_array_equal(path, prior)
            records.append((interval, backbone, len(choice), sum(choice == 'local')))
    result = pd.DataFrame(records, columns=['interval', 'backbone', 'issues', 'local'])
    grouped = result.groupby(['interval', 'backbone'])
    assert (grouped.size() == 59).all()
    print(grouped.sum().to_string())


if __name__ == '__main__':
    check()
