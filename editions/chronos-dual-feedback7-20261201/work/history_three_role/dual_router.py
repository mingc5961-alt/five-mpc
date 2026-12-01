"""Authorize memories with the established short shadow; when authorized, issue the long proposal."""
import numpy as np


def apply_authorized_long(short_output, short_action, native, local, short_external, long_external):
    """Short-window actions come from route_centers on its own shadow disclosures.

    Keep logging the short external expert even after issuing the long path. Never
    use the actual long output to backfill paid-error evidence for the short expert.
    """
    short_action=np.asarray(short_action)
    if not np.isin(short_action,['native','local','external']).all():
        raise ValueError('Unrecognized short-shadow action')
    approved=short_action=='external'
    expected=np.where(approved[:,None,None],short_external,
                      np.where((short_action=='local')[:,None,None],local,native))
    np.testing.assert_array_equal(short_output,expected)
    out=np.where(approved[:,None,None],long_external,short_output)
    np.testing.assert_array_equal(out[~approved],short_output[~approved])
    np.testing.assert_allclose(out[:,0],native[:,0],rtol=0,atol=1.e-10)
    return out
