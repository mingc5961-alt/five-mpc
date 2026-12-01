"""Regression checks for the causal long-band feedback gate (no model forward)."""
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK / "three_role"))
from center_router import GRID, route_centers


def candidates(t):
    velocity = np.array([2., 1., 0.])
    points = t[:, None] * velocity
    exact = points[:, None] + GRID[None, :, None] * velocity
    offset = np.minimum(GRID, 1.)[:, None] * np.array([0., 2., 0.])
    return points, exact, exact + offset, exact + 2*offset


def run():
    t = np.arange(25) * 3.5
    p, exact, native, wrong = candidates(t)
    legacy, old = route_centers(t, p, native, wrong, exact)
    dense, diag = route_centers(t, p, native, wrong, exact, feedback_mode="paid_sparse_v1")
    np.testing.assert_array_equal(legacy, dense)
    for field, arr in old.items():
        np.testing.assert_array_equal(arr, diag[field])

    t = np.arange(25) * 7.
    p, exact, native, wrong = candidates(t)
    for local, external, expected in [(exact, wrong, "local"), (wrong, exact, "external")]:
        _, diag = route_centers(t, p, native, external, local, feedback_mode="paid_sparse_v1")
        assert (diag["feedback_band"][1:] == "single_long").all()
        assert (diag["paired_receipts"] == 0).all()
        assert (diag["choice"][1:3] == "native").all()
        assert (diag["choice"][3:] == expected).all()
        for end in (4, 9, 20):
            _, prefix = route_centers(t[:end], p[:end], native[:end], external[:end],
                                      local[:end], feedback_mode="paid_sparse_v1")
            for field, arr in prefix.items():
                np.testing.assert_array_equal(arr, diag[field][:end])

    t = np.arange(8) * 14.
    p, exact, native, wrong = candidates(t)
    _, diag = route_centers(t, p, native, exact, wrong, feedback_mode="paid_sparse_v1")
    assert (diag["single_receipts"] == 0).all()
    assert (diag["paired_receipts"] == 0).all()
    assert (diag["choice"][1:] == "native").all()
    # A sparse candidate after [13, 2] s gets no automatic cold-external priority.
    t = np.array([0., 13., 15.])
    p, exact, native, wrong = candidates(t)
    _, diag = route_centers(t, p, native, exact, wrong, feedback_mode="paid_sparse_v1")
    assert diag["feedback_band"][-1] == "none" and diag["choice"][-1] == "native"
    print("Dense parity, sparse local/external wins, abstention and prefix causality passed.")


if __name__ == "__main__":
    run()
