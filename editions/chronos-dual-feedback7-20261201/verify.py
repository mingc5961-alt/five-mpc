"""Verify release bytes, sample sizes, accounting invariants and published group means."""
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/'results/current'/name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(domain, expected):
    keys = ('scene', 'schedule', 'backbone', 'head')
    groups = defaultdict(list)
    seen = set()
    for row in read(domain+'_units.csv'):
        key = tuple(row[k] for k in keys)
        ident = (*key, row['unit'])
        assert ident not in seen, ident
        seen.add(ident)
        groups[key].append(row)
        if domain == 'sim':
            duration = sum(float(row[k]) for k in ('data_s','sensing_s','switch_s','idle_s'))
            assert abs(duration-180) < 1e-6
            assert math.isclose(float(row['net_mbps'])*180/1000, float(row['delivered_gbit']), abs_tol=1e-8)
        if row['schedule'] == '7s':
            assert int(row['external_support']) == 0
    summaries = read(domain+'_means.csv')
    assert len(groups) == len(summaries) == 16
    for row in summaries:
        key = tuple(row[k] for k in keys)
        units = groups.pop(key)
        assert len(units) == expected
        for field in row.keys()-set(keys):
            actual = mean(float(u[field]) for u in units)
            assert math.isclose(actual,float(row[field]),abs_tol=1e-8), (key,field)
    assert not groups


if __name__ == '__main__':
    for line in (ROOT/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
    check('sim',4)
    check('field',59)
    print('OK: hashes, all 32 current summary rows, paired unit counts and simulated airtime/bit ledgers.')
