import numpy as np
from .. import coords

def make_map(tod,
             P=None, wcs_kernel=None,
             res=0.1 * coords.DEG,
             cuts=None,
             det_weights=None,
             center_on=None):
    """Generates maps of temperature and polarization from unmodulated
    data (like the LAT). 

    You would use this function to make a quick (filter+)bin CMB map. Also useful
    for making maps centered on rapidly moving sources (e.g. drone or satellites).
    You could also use it for making planet-centered beam maps, but there is already
    a specific mapmaker for that (coords.planets.make_map).

    Parameters
    ----------
    tod : sotodlib.core.AxisManager
        An AxisManager object
    P : sotodlib.coords.pmat
        Projection Matrix to be used for mapmaking. If None, it is
        generated from `wcs_kernel` or `center_on`.
    wcs_kernel : enlib.wcs.WCS or None, optional
        The WCS object used to generate the output map.
        If None, a new WCS object with a Cartesian projection and a resolution of `res` will be created.
    center_on: None or str
        Name of point source. If specified, Source-centered map with a tangent projection will be made.
        If None, wcs_kernel will be used to generate a projection matrix.
    res : float, optional
        The resolution of the output map, in radian.
    cuts : RangesMatrix or None, optional
        A RangesMatrix that identifies samples that should be excluded from projection operations.
        If None, no cuts will be applied.
    det_weights : array-like or None, optional
        The detector weights to use in the map-making for the signal timestream.

    Returns
    -------
    A dictionary which contains:
    'map' : enmap.ndmap
        map of temperature and polarization
    'weighted_map' : enmap.ndmap
        The inverse variance weighted map of temperature and polarization
    'weight' : enmap.ndmap
        The map of inverse variance weights used in the map-making process.

    """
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
