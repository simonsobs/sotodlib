#!/usr/bin/env python3

# Copyright (c) 2026-2026 Simons Observatory.
# Full license can be found in the top level "LICENSE" file.

"""
This script finds the atomic map filter combination that optimizes
the signal to noise in the coadd.  Ported from the original at:

pwg-scripts/pwg-tds/sat-filter-study/common_mode_study/optimize.py

With updates to support different directory structures and some other
options.

"""

import argparse
import os
import pickle
import re
from time import time

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cbook import flatten
from ruamel.yaml import YAML
from toast.mpi import MPI
from toast.pixels_io_healpix import read_healpix
from toast.traits import string_to_trait, trait_to_string
from toast.utils import memreport

import toast

from .so_fb_optimize_ga import Individual, WaferObservation, fit_noise_model
from .so_fb_optimize_mapcache import MapCache


def load_first_guess(comm, outdir, input_map, mode):
    first_guess = None
    all_paths = None

    if comm is None or comm.rank == 0:
        fname = f"{outdir}/optimized_step0000.pck"
        if os.path.isfile(fname):
            print(f"Loading first guess from {fname}")
            with open(fname, "rb") as f:
                first_guess = pickle.load(f)
            try:
                all_paths = first_guess.all_paths
            except:
                # Old style pickle file
                first_guess, all_paths = first_guess
    if comm is not None:
        all_paths = comm.bcast(all_paths)
        if all_paths is not None:
            # Successful load. Broadcast the first_guess 
            first_guess = comm.bcast(first_guess)

    return first_guess, all_paths


def save_first_guess(comm, outdir, first_guess, all_paths):
    if comm is None or comm.rank == 0:
        fname = f"{outdir}/optimized_step0000.pck"
        print(f"Saving first guess to {fname}")
        with open(fname, "wb") as f:
            pickle.dump(first_guess, f)


def list_paths(comm, indir, map_pattern, filter_prefix="HIERARCH FILTER"):
    # My goal is to return the paths to and properties of the maps as keys/values in a dict.
    # The key is the map name
    # This function opens the header of the file matching map_pattern to see
    # what parameters are in the folder, assuming they start with filter_prefix in there
    nobs = 0
    nmaps = 0
    all_obs = []
    all_paths_dict = dict()

    """ Let's assume the directory structure is like this:
    top directory/however many layers of filtering choices/obs_id-wafer/maps
    """
    if comm is None or comm.rank == 0:
        for root, dirs, files in os.walk(indir):
            for file in files:
                if file.endswith(f"{map_pattern}.h5"):
                    map_path = os.path.join(root, file)
                    _, header = read_healpix(map_path, h=True)
                    oid = header["OBS"]
                    filter_dict = {
                        k.split(":")[1]: v
                        for k, v in header.items()
                        if k.startswith(filter_prefix)
                    }
                    # I'm not super convinced by my choice of the map path as key
                    all_paths_dict[map_path] = {
                        "obs_id-wafer": oid,
                        "filter_choices": filter_dict,
                    }
                    nmaps += 1
                    if oid not in all_obs:
                        all_obs.append(oid)
                        nobs += 1

        print(
            f"Found a total of {nmaps} configs for {nobs} wafer observations ",
            flush=True,
        )

    if comm is not None:
        all_paths_dict = comm.bcast(all_paths_dict)
        all_obs = comm.bcast(all_obs)

    return all_paths_dict, all_obs




def main(opts=None, comm=None):
    log = toast.utils.Logger.get()

    # Get optional MPI parameters
    rank = 0
    ntask = 1
    if comm is not None:
        rank = comm.rank
        ntask = comm.size
    prefix = f"{rank:04} : "

    parser = argparse.ArgumentParser(description="Find optimal filter configuration")
    
    parser.add_argument(
        "--hybridize",
        required=False,
        default=False,
        action="store_true",
        help="Hybridize better candidates by combining best steps",
    )

    parser.add_argument(
        "--band",
        default="f150",
        help="One of f090, f150, f230, f280",
    )

    parser.add_argument(
        "--mode",
        default="IQU",
        help="One of I, IQU",
    )

    parser.add_argument(
        "--sampling-mode",
        default="step",
        help="'step' or 'full'",
    )

    parser.add_argument(
        "--map_pattern",
        default="noiseweighted_filtered_map",
        help="how the map files end, minus extension",
    )

    parser.add_argument(
        "--incov_pattern",
        default="filtered_incov",
        help="how the inverse covariance files end, minus extension",
    )

    parser.add_argument(
        "--fname_input",
        default="cmb_map_SAT_{band}_w25.healpix.nside0512.fits",
        help="Input map to compare to simulations",
    )

    parser.add_argument(
        "--cachedir",
        default="map_cache",
        help="Map cache to use",
    )

    parser.add_argument(
        "--indir",
        required=True,
        help="Input directory for filtered observation maps",
    )

    parser.add_argument(
        "--indir-tf",
        required=True,
        help="Input directory for simulated observation maps",
    )

    parser.add_argument(
        "--outdir",
        required=True,
        help="Output directory for optimization outputs",
    )

    parser.add_argument(
        "--nstep",
        default=1000,
        type=int,
        help="Maximum number of optimization steps",
    )

    parser.add_argument(
        "--wbin",
        default=30,
        type=int,
        help="Width of ell bins in score function",
    )

    parser.add_argument(
        "--score-function",
        default="optimistic",
        help="Score function to maximize",
    )

    parser.add_argument(
        "--nflip",
        default=10,
        type=int,
        help="Number of signflips",
    )

    parser.add_argument(
        "--theory",
        default="planck2018.pck",
        help="Pickle file with CAMB results for evaluating SNR",
    )

    parser.add_argument(
        "--config-pattern",
        required=False,
        help="Regex to match against the filter configuration string",
    )

    args = parser.parse_args(args=opts)

    fname_input = args.fname_input.format(band=args.band)

    if comm is None or comm.rank == 0:
        os.makedirs(args.outdir, exist_ok=True)
        # Load fiducial C_ell
        with open(args.theory, "rb") as f:
            theory = pickle.load(f)
        theory_ell = theory["ells"]
        # theory = [
        #     theory["TT"],
        #     theory["EE"],
        #     theory["BB_primordial"] + theory["BB_lensing"]
        # ]
        # Apply Gaussian beam to fiducial C_ell
        fwhm_arcmin = {
            "f030" : 91.0,
            "f040" : 63.0,
            "f090" : 30.0,
            "f150" : 17.0,
            "f230" : 11.0,
            "f290" : 9.0,
        }[args.band]
        bl = hp.gauss_beam(
            np.radians(fwhm_arcmin / 60), lmax=theory_ell[-1], pol=True
        ).T
        theory["TT"] *= bl[0][2:]**2
        theory["EE"] *= bl[1][2:]**2
        theory["BB_primordial"] *= bl[2][2:]**2
        theory["BB_lensing"] *= bl[2][2:]**2
    else:
        theory = None
    if comm is not None:
        theory = comm.bcast(theory)


    if rank == 0:
        print(f"Running Optimize with {ntask} NPI tasks")
    prefix = f"{rank:04} : "

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    if rank == 0:
        print(f"Start of the workflow:  {mem}")

    # (
    #     indir,
    #     indir_tf,
    #     outdir,
    #     band,
    #     theory,
    #     fname_input,
    #     nstep,
    #     mode,
    #     cachedir,
    #     wbin,
    #     score_function,
    #     sampling_mode,
    #     nflip,
    #     hybridize,
    #     pattern,
    # ) = init(comm)

    mapcache = MapCache(comm=comm, prefix=prefix, cachedir=f"{args.cachedir}/{args.band}")
    input_map = read_healpix(fname_input, [0, 1, 2], nest=False)

    first, all_paths = load_first_guess(comm, args.outdir, input_map, args.mode)

    # Temporary fix for old, saved guesses
    if first is not None and not hasattr(first, "band"):
        first.band = args.band
        first.band_tf = args.band
    # Temporary fix ends

    # Temporary fix for old, saved guesses
    if first is not None and not hasattr(first, "wbin"):
        first.wbin = args.wbin
        first.score_function = args.score_function
    # Temporary fix ends

    if all_paths is None:
        all_paths, all_obs = list_paths(comm, args.indir, args.map_pattern)

    mapcache.load()
    if not mapcache.loaded:
        if comm is None or comm.rank == 0:
            # Check that all listed maps exist
            missing_dirs = ""
            missing_files = ""
            for path, values in all_paths.items():
                """
                [OPTIONS FILTER HERE]
                """
                folder = "".join(path.split("/")[:-1])
                if not os.path.isdir(folder):
                    missing_dirs += f"{path}\n"
                if not os.path.isdir(folder.replace(args.indir, args.indir_tf)):
                    missing_dirs += f"{folder.replace(args.indir, args.indir_tf)}\n"
                for fname in (path, 
                              path.replace(args.map_pattern, args.incov_pattern), 
                              path.replace(args.indir, args.indir_tf),
                              path.replace(args.indir, args.indir_tf).replace(args.map_pattern, args.incov_pattern)):
                    
                    if not os.path.isfile(fname):
                        missing_files += f"{fname}\n"

            if len(missing_dirs) != 0:
                msg = f"ERROR: following folders are not available on disk:\n{missing_dirs}"
                raise RuntimeError(msg)
            if len(missing_files) != 0:
                msg = f"ERROR: following files could not be found on disk:\n{missing_files}"
                raise RuntimeError(msg)
        if comm is not None:
            comm.Barrier()
        mapcache.load_maps(list(all_paths.keys()))
        mapcache.save()
    if comm is not None:
        comm.Barrier()
    cache = mapcache.to_dict()

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    if rank == 0:
        print(f"After loading map cache:  {mem}")
    return
    if first is None:
        first = generate_first_guess(
            comm,
            all_obs,
            theory,
            args.outdir,
            fname_input,
            args.indir,
            args.indir_tf,
            args.band,
            cache,
            all_paths,
            input_map,
            args.mode,
            args.wbin,
            args.score_function,
            args.nflip,
        )
        save_first_guess(comm, args.outdir, first, all_paths)

    first.prefix = prefix
    first.outdir = args.outdir

    if rank == 0:
        nobs = len(first.observations)
        nobs_task = int(nobs / ntask)
        if nobs_task * ntask < nobs:
            nobs_task += 1
        print(
            f"There are {nobs} wafer observations, {ntask} tasks and {nobs/ntask} "
            f"observations per task."
        )
        ntask_use = int(nobs / nobs_task)
        if ntask_use * nobs_task < nobs:
            ntask_use += 1
        ntask_idle = ntask - ntask_use
        print(f"There will be {ntask_idle} tasks with no observations.")

    current = first
    fitness = [current.fitness()]

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    if rank == 0:
        print(f"Before iterations:  {mem}")

    for step in range(1, args.nstep + 1):
        # for step in range(700, nstep + 1):
        next_ = get_next(
            comm,
            prefix,
            args.outdir,
            current,
            first,
            step,
            cache,
            all_paths,
            input_map,
            args.sampling_mode,
            args.band,  # temporary
            args.wbin,
            args.score_function,
            args.hybridize,
        )
        if next_ is None or next_.name == current.name:
            if args.sampling_mode == "step":
                if comm is None or comm.rank == 0:
                    print(
                        f"Failed to improve fitness with steps, switching to "
                        f"full optimization"
                    )
                args.sampling_mode = "full"
                next_ = current
            else:
                break
        if comm is None or comm.rank == 0:
            plot(
                args.outdir,
                first,
                next_,
                step,
                args.mode,
                args.sampling_mode,
                args.wbin,
                args.score_function,
                args.hybridize,
            )
            save_config(args.outdir, next_, step)
        next_.prefix = prefix
        current = next_
        fitness.append(current.fitness())

    plot_fitness(comm, args.outdir, fitness)
    if comm is None or comm.rank == 0:
        if next_ is None:
            save_config(args.outdir, current)
        else:
            save_config(args.outdir, next_)






def cli():
    world, procs, rank = toast.mpi.get_world()
    with toast.mpi.exception_guard(comm=world):
        main(opts=None, comm=world)


if __name__ == "__main__":
    cli()
