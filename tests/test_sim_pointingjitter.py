# Copyright (c) 2024 Simons Observatory.
# Full license can be found in the top level "LICENSE" file.

"""Check functionality of the Pointing Jitter simulation

"""

import unittest

import astropy.units as u
import numpy as np

try:
    # Import sotodlib toast module first, which sets global toast defaults
    import toast
    import toast.ops
    import toast.qarray as qa

    from toast.observation import default_values as defaults

    import sotodlib.toast as sotoast
    import sotodlib.toast.ops as so_ops
    toast_available = True
except ImportError as e:
    toast_available = False

from ._helpers import (calibration_schedule, close_data_and_comm,
                      simulation_test_data)


class SimJitterTest(unittest.TestCase):

    def test_sim_tangentjitter(self):
        if not toast_available:
            print("toast cannot be imported- skipping unit tests", flush=True)
            return

        comm, procs, rank = toast.get_world()
        data = simulation_test_data(
            comm,
            telescope_name="SAT1",
            wafer_slot="w28",
            bands="SAT_f090",
            sample_rate=10.0 * u.Hz,
            thin_fp=1,
            cal_schedule=False,
        )

        pointing = toast.ops.PointingDetectorSimple(
            name="det_pointing_radec",
            quats="quats_radec",
            boresight=defaults.boresight_radec,
            shared_flag_mask=0,
        )

        weights = toast.ops.StokesWeights(
            name="weights_radec",
            weights="weights_radec",
            mode="IQU",
            detector_pointing=pointing,
        )

        # Simple test just confirms that the operator functions
        sigma_az = 30
        so_ops.PointingJitter(
            sigma_az=sigma_az,
            method='tangent'
        ).apply(data)

        # Make sure the magnitude of the effect is not crazy

        
        before = np.array(data.obs[0].shared["boresight_azel"].data)
        after = np.array(data.obs[0].shared["boresight_azel_jitter"].data)

        bquat = np.array(before)
        qbang = np.zeros((3, bquat.shape[0]), dtype=np.float64)
        qbang[0], qbang[1], qbang[2] = qa.to_lonlat_angles(bquat)
        qbang[0] *= 180.0 / np.pi * 3600
        qbang[1] *= 180.0 / np.pi * 3600

        oquat = np.array(after)
        obang = np.zeros((3, oquat.shape[0]), dtype=np.float64)
        obang[0], obang[1], obang[2] = qa.to_lonlat_angles(oquat)
        obang[0] *= 180.0 / np.pi * 3600
        obang[1] *= 180.0 / np.pi * 3600

        lon_sigma = np.std(obang[0] - qbang[0])
        lat_sigma = np.std(obang[1] - qbang[1])

        diff = np.array([lon_sigma, lat_sigma])
        expected = np.array([sigma_az, 0.0])
        np.testing.assert_allclose(diff, expected, atol=1)

        close_data_and_comm(data)

    def test_sim_radialjitter(self):
        if not toast_available:
            print("toast cannot be imported- skipping unit tests", flush=True)
            return

        comm, procs, rank = toast.get_world()
        data = simulation_test_data(
            comm,
            telescope_name="SAT1",
            wafer_slot="w28",
            bands="SAT_f090",
            sample_rate=10.0 * u.Hz,
            thin_fp=1,
            cal_schedule=False,
        )

        pointing = toast.ops.PointingDetectorSimple(
            name="det_pointing_radec",
            quats="quats_radec",
            boresight=defaults.boresight_radec,
            shared_flag_mask=0,
        )

        weights = toast.ops.StokesWeights(
            name="weights_radec",
            weights="weights_radec",
            mode="IQU",
            detector_pointing=pointing,
        )

        # Simple test just confirms that the operator functions
        sigma_r = 30
        so_ops.PointingJitter(
            sigma_r=sigma_r,
            method='radial'
        ).apply(data)

        # Make sure the magnitude of the effect is not crazy

        
        before = np.array(data.obs[0].shared["boresight_azel"].data)
        after = np.array(data.obs[0].shared["boresight_azel_jitter"].data)

        bquat = np.array(before)
        qbang = np.zeros((3, bquat.shape[0]), dtype=np.float64)
        qbang[0], qbang[1], qbang[2] = qa.to_lonlat_angles(bquat)
        qbang[0] *= 180.0 / np.pi * 3600
        qbang[1] *= 180.0 / np.pi * 3600

        oquat = np.array(after)
        obang = np.zeros((3, oquat.shape[0]), dtype=np.float64)
        obang[0], obang[1], obang[2] = qa.to_lonlat_angles(oquat)
        obang[0] *= 180.0 / np.pi * 3600
        obang[1] *= 180.0 / np.pi * 3600

        lon_sigma = np.std(obang[0] - qbang[0])
        lat_sigma = np.std(obang[1] - qbang[1])

        diff = np.array([lon_sigma, lat_sigma])
        expected = np.array([sigma_r, sigma_r])
        np.testing.assert_allclose(diff, expected, atol=1)

        close_data_and_comm(data)

if __name__ == '__main__':
    unittest.main()
