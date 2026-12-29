import numpy as np
from .. import coords

def make_map(tod,
             P=None, wcs_kernel=None,
             res=0.1 * coords.DEG,
             cuts=None,
             det_weights=None,
             center_on=None):
    if tod.signal is not None:
        signal = tod['signal']

    if P is None:
        if center_on is None:
            if wcs_kernel is None:
                wcs_kernel = coords.get_wcs_kernel('car', 0, 0, res)
            P = coords.P.for_tod(
                tod=tod, wcs_kernel=wcs_kernel, cuts=cuts, comps='TQU')
        else:
            P, X = coords.planets.get_scan_P(tod, planet=center_on, res=res)


    if det_weights is None:
        det_weights = np.ones(tod.dets.count, dtype='float32')

    # T map and weight
    mTQU_weighted = P.to_map(tod=tod, signal=signal, comps='TQU', det_weights=det_weights)  # right hand side
    wTQU = P.to_weights(tod, signal=signal, comps='TQU', det_weights=det_weights)           # left hand side

    # remove weights
    mTQU = P.remove_weights(signal_map=mTQU_weighted, weights_map=wTQU, comps='TQU')

    output = {'map': mTQU,
             'weighted_map': mTQU_weighted,
             'weight': wTQU}
    return output
