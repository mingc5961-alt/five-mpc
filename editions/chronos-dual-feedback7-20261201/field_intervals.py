"""Recompute flight-weighted, date-clustered paired intervals from published unit rows."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def intervals(units, dates):
    units = units.copy()
    units['date'] = units.unit.map(dates)
    assert not units.date.isna().any() and units.date.nunique() == 13
    rows = []
    for (schedule, backbone), sub in units.groupby(['schedule','backbone']):
        for arm, base in [('E40','G'), ('L','G'), ('EL40','E40')]:
            for metric in ('missed_s','unsafe_s'):
                v = sub.pivot(index=['date','unit'], columns='head', values=metric)
                d = (v[arm]-v[base]).groupby(level=0).agg(['sum','count'])
                sample = np.random.default_rng(918).integers(len(d),size=(10000,len(d)))
                estimates = d['sum'].to_numpy()[sample].sum(1) / d['count'].to_numpy()[sample].sum(1)
                lo,hi = np.quantile(estimates,[.025,.975])
                rows.append(dict(schedule=schedule,backbone=backbone,arm=arm,base=base,
                                 metric=metric,mean=d['sum'].sum()/d['count'].sum(),low=lo,high=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    dates = pd.read_csv(ROOT/'results/current/flight_dates.csv').set_index('unit').date
    result = intervals(pd.read_csv(ROOT/'results/current/field_units.csv'), dates)
    pd.testing.assert_frame_equal(result, pd.read_csv(ROOT/'results/current/field_paired.csv'))
    print('OK: all 24 flight-paired intervals match.')
