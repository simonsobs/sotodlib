# A new TOAST operator for adding a pointing jitter to the telescope pointing.
# This is modeled after the HWP Wobble operator.
# Author : Henry Nachman

import numpy as np
import toast
from toast.timing import function_timer
from toast.traits import trait_docs, Int, Unicode, List, Float
from toast.ops.operator import Operator
from toast.utils import Logger
from toast.observation import default_values as defaults
import toast.qarray as qa
import astropy.units as u


@trait_docs
class PointingJitter(Operator):
    """
    Operator that adds a simulated jitter to the telescope pointing.

    There are two different methods for applying jitter (specified by method arg)
    - tangent-plane / Cartesian coordinates (method='tangent')
    - radial coordinates (method='radial')

    1. The tangent-plane / Cartesian method:
        * \u0394_lon = -\u03c3_az Z_az - Asin(f t)
        * \u0394_lat = \u03c3_el Z_el + Asin(f t)
        * \u0394_psi = \u03c3_psi Z_psi

    2. The radial method: This jitter is defined as a
    radial offset in az el coordinates using a Box-Muller transform.
    Where the radial and angular components are drawn from Uniform'
    distributions as follows:
        * r = \u03c3_r  \u221a(-2 ln(U_2))
        * \u03b8 = 2 \u03c0 U_1

    And the deflections in lon, lat, psi coordinates are thus:
        * \u0394_lon = r cos(\u03b8)
        * \u0394_lat = r sin(\u03b8)
        * \u0394_psi = \u03c3_psi * Z_1

    """

    API = Int(0, help="Internal interface version for this operator")

    seed = Int(0, help="Random number generator seed for the pointing jitter")

    # Method Tag
    method = Unicode(
        "tangent",
        help="Tag specifying the type of jitter to add. Choose from `tangent`, or `radial`. (default='tangent')",
    )

    # TanCart Tags
    sigma_az = Float(
        0.0,
        help="Gaussian az offset rms [arcsec] to be applied to the telescope boresight pointing",
    )

    sigma_el = Float(
        0.0,
        help="Gaussian el offset rms [arcsec] to be applied to the telescope boresight pointing",
    )

    sigma_psi = Float(
        0.0,
        help="Gaussian roll offset (corotator) rms [arcsec] to be applied to the telescope boresight pointing",
    )

    sin_amp = Float(
        0.0,
        help="The amplitude of the sinusoidal jitter (in radians) to be applied to the telescope boresight pointing",
    )

    sin_freq = Float(
        0.0,
        help="The frequency of the sinusoidal jitter (in rad/samples) to be applied to the telescope boresight pointing",
    )

    # Radial Method
    sigma_r = Float(
        0.0,
        help="Gaussian r offset rms [arcsec] to be applied to the telescope boresight pointing",
    )

    variance_r = Float(
        0.0,
        help=r"The variance in the jitter value as defined by $\sigma_r^2$. This overwrites the sigma_r parameter.",
    )

    # Other Inputs
    boresight_azel = Unicode(
        defaults.boresight_azel,
        allow_none=True,
        help="Observation shared key for boresight Az/El",
    )

    boresight_azel_out = Unicode(
        "boresight_azel_jitter",
        allow_none=True,
        help="Output key of modified boresight azel. If None, modify the input key in place",
    )

    boresight_radec = Unicode(
        defaults.boresight_radec,
        allow_none=True,
        help="Observation shared key for boresight RA/Dec",
    )

    boresight_radec_out = Unicode(
        "boresight_radec_jitter",
        allow_none=True,
        help="Output key of modified boresight radec. If None, modify the input key in place",
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @function_timer
    def _exec(self, data, detectors=None, **kwargs):
        log = Logger.get()
        # Search the arguments to determine which method has been specified
        if self.sigma_r != 0.0:
            # radial argument has been specified
            self.method = "radial"
        log.info(f"\nExecuting PointingJitter operator with method : {self.method}")
        # Apply the corresponding method
        if self.method == "tangent":
            if self.variance_r != 0.0:
                # Variance has been defined - set sigma az and sigma el to sqrt of variance
                self.sigma_az = (
                    np.sqrt((self.variance_r * u.arcsec * u.arcsec)).to(u.rad).value
                )
                self.sigma_el = (
                    np.sqrt((self.variance_r * u.arcsec * u.arcsec)).to(u.rad).value
                )
            # If variance is not defined, use the input sigma_az and sigma_el
            if self.sigma_az == 0.0 and self.sigma_el == 0.0 and self.sigma_psi == 0.0:
                raise ValueError(
                    "Tangent jitter has been enabled, but jitter amount"
                    "- sigma_az, el, psi or variance_r - have not been specified or are 0."
                    "Please specify a jitter amount, change the jitter method, or "
                    "disable the jitter operator."
                )
            # Convert the jitter amounts from arcsec to radians
            self.sigma_az = (self.sigma_az * u.arcsec).to(u.rad).value
            self.sigma_el = (self.sigma_el * u.arcsec).to(u.rad).value
            self.sigma_psi = (self.sigma_psi * u.arcsec).to(u.rad).value
            for ob in data.obs:
                num_samples = ob.n_local_samples
                first = ob.local_index_offset
                # Draw from random Gaussian
                draws = [
                    toast.rng.random(
                        num_samples,
                        key=(self.seed, ob.uid),
                        counter=(i, first),
                        sampler="gaussian",
                    )
                    for i in range(3)
                ]
                t = np.arange(first, first + num_samples)

                # Make a sinusoidal term
                sine_term = self.sin_amp * np.sin(self.sin_freq * t)

                # Make the jitter terms
                lon_noise = -self.sigma_az * draws[0] - sine_term
                lat_noise = self.sigma_el * draws[1] + sine_term
                psi_noise = self.sigma_psi * draws[2]  # No sine term for corotator

                # Get the pointing data and convert to lon lat
                azel_nom = ob.shared[self.boresight_azel].data
                lon_arr, lat_arr, psi_arr = qa.to_lonlat_angles(azel_nom)
                # add the noise term
                lon_arr += lon_noise
                lat_arr += lat_noise
                psi_arr += psi_noise

                azel_jitter = qa.from_lonlat_angles(lon_arr, lat_arr, psi_arr)
                # azel jitter is the jittered quaternion
                # to get deflection quaternion, we need to multiply by the inverse of the nominal quaternion

                q_off = qa.mult(qa.inv(azel_nom), azel_jitter)

                # Apply the deflection to the azel and radec boresight pointing objects
                for key_in, key_out in (
                    (self.boresight_azel, self.boresight_azel_out),
                    (self.boresight_radec, self.boresight_radec_out),
                ):
                    key_out = key_out or key_in
                    if key_out not in ob.shared:
                        # Assigns to the output key if it doesn't exist yet
                        ob.shared.create_column(
                            key_out, shape=(num_samples, 4), dtype=np.float64()
                        )
                    new = None
                    if ob.comm_col_rank == 0:
                        new = qa.mult(ob.shared[key_in].data, q_off)
                        # Now we get the new jittered pointing (in the given coordinate system)
                        # By multiplying the input nominal pointing by the deflection quaternion
                    ob.shared[key_out].set(new, fromrank=0)

        if self.method == "radial":
            if self.variance_r != 0.0:
                # Variance has been defined - set sigma r to sqrt
                self.sigma_r = (
                    np.sqrt((self.variance_r * u.arcsec * u.arcsec)).to(u.rad).value
                )
            if self.sigma_r == 0.0:
                raise ValueError(
                    "Radial jitter has been enabled, but jitter amount"
                    "(sigma_r or variance_r) has not been specified or is 0."
                    "Please specify a jitter amount, change the jitter method, or "
                    "disable the jitter operator."
                )
            # Convert from arcsec to radians
            self.sigma_r = (self.sigma_r * u.arcsec).to(u.rad).value
            self.sigma_psi = (self.sigma_psi * u.arcsec).to(u.rad).value
            for ob in data.obs:
                num_samples = ob.n_local_samples
                first = ob.local_index_offset
                # Draw from random Gaussian
                draws = [
                    toast.rng.random(
                        num_samples,
                        key=(self.seed, ob.uid),
                        counter=(2 + i, first),
                        sampler="gaussian",
                    )
                    for i in range(1)
                ]

                uniform_draws = [
                    toast.rng.random(
                        num_samples,
                        key=(self.seed, ob.uid),
                        counter=(i, first),
                        sampler="uniform_01",
                    )
                    for i in range(2)
                ]
                t = np.arange(first, first + num_samples)

                # Define the Box-Muller Transform
                r_sample = self.sigma_r * np.sqrt(-2 * np.log(uniform_draws[0]))
                theta_sample = 2 * np.pi * np.array(uniform_draws[1])

                # Switch to Cartesian (lon/lat) coordinates
                lon_noise = r_sample * np.cos(theta_sample)
                lat_noise = r_sample * np.sin(theta_sample)
                psi_noise = self.sigma_psi * draws[0]

                azel_nom = ob.shared[self.boresight_azel].data
                lon_arr, lat_arr, psi_arr = qa.to_lonlat_angles(azel_nom)
                # add the noise term
                lon_arr += lon_noise
                lat_arr += lat_noise
                psi_arr += psi_noise

                azel_jitter = qa.from_lonlat_angles(lon_arr, lat_arr, psi_arr)
                # azel jitter is the jittered quaternion
                # to get deflection quaternion, we need to multiply by the inverse of the nominal quaternion

                q_off = qa.mult(qa.inv(azel_nom), azel_jitter)

                for key_in, key_out in (
                    (self.boresight_azel, self.boresight_azel_out),
                    (self.boresight_radec, self.boresight_radec_out),
                ):
                    key_out = key_out or key_in
                    if key_out not in ob.shared:
                        # Assigns to the output key if it doesn't exist yet
                        ob.shared.create_column(
                            key_out, shape=(num_samples, 4), dtype=np.float64()
                        )
                    new = None
                    if ob.comm_col_rank == 0:
                        new = qa.mult(ob.shared[key_in].data, q_off)
                        # Now we get the new jittered pointing (in the given coordinate system)
                        # By multiplying the input nominal pointing by the deflection quaternion
                    ob.shared[key_out].set(new, fromrank=0)

    def _finalize(self, data, **kwargs):
        return

    def _requires(self):
        req = {
            "meta": list(),
            "shared": [self.boresight_radec, self.boresight_azel],
            "detdata": list(),
            "intervals": list(),
        }
        return req

    def _provides(self):
        outs = [
            self.boresight_azel_out or self.boresight_azel,
            self.boresight_radec_out or self.boresight_radec,
        ]
        return_dict = {
            "shared": outs,
            "detdata": list(),
            "intervals": list(),
            "meta": list(),
        }
        return return_dict
