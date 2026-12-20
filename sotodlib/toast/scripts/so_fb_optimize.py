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
import yaml
from matplotlib.cbook import flatten
from toast.mpi import MPI
from toast.pixels_io_healpix import read_healpix
from toast.traits import string_to_trait, trait_to_string
from toast.utils import memreport

import toast

from .so_fb_optimize_ga import Individual, WaferObservation, fit_noise_model
from .so_fb_optimize_mapcache import MapCache


def load_first_guess(comm, outdir, input_map, mode):
    log = toast.utils.Logger.get()
    first_guess = None
    all_paths_dict = None

    if comm is None or comm.rank == 0:
        fname = f"{outdir}/optimized_step0000.pck"
        if os.path.isfile(fname):
            log.info(f"Loading first guess from {fname}")
            with open(fname, "rb") as f:
                first_guess = pickle.load(f)
            try:
                all_paths_dict = first_guess.all_paths
            except:
                # Old style pickle file
                first_guess, all_paths_dict = first_guess
    if comm is not None:
        all_paths_dict = comm.bcast(all_paths_dict)
        if all_paths_dict is not None:
            # Successful load. Broadcast the first_guess
            first_guess = comm.bcast(first_guess)

    return first_guess, all_paths_dict


def save_first_guess(comm, outdir, first_guess, all_paths_dict):
    log = toast.utils.Logger.get()
    if comm is None or comm.rank == 0:
        fname = f"{outdir}/optimized_step0000.pck"
        log.info(f"Saving first guess to {fname}")
        with open(fname, "wb") as f:
            pickle.dump(first_guess, f)


def list_paths(comm, indir, map_pattern, filter_prefix="HIERARCH FILTER"):
    # My goal is to return the paths to and properties of the maps as keys/values in a dict.
    # The key is the map name
    # This function opens the header of the file matching map_pattern to see
    # what parameters are in the folder, assuming they start with filter_prefix in there
    log = toast.utils.Logger.get()
    nobs = 0
    nmaps = 0
    all_obs = []
    all_paths_dict = {}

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
                        "oid": oid,
                        "filter_dict": filter_dict,
                    }
                    nmaps += 1
                    if oid not in all_obs:
                        all_obs.append(oid)
                        nobs += 1

        log.info_rank(f"Found a total of {nmaps} configs for {nobs} wafer observations")

    if comm is not None:
        all_paths_dict = comm.bcast(all_paths_dict)
        all_obs = comm.bcast(all_obs)

    return all_paths_dict, all_obs


def downselect_filter_configs(all_paths_dict, selection_rules, comm=None):
    """ 
    Drop wafer-obs maps whose filter choices conflict with selection_rules.

    Arguments:
    all_path_dict: a dictionary with the filters for the map at the location
        indicated by the key
    selection_rules: a dictionary with the filters for which we only wish to
        optimize over specific values. Filter names are keys and values are 
        strings or lists of strings.
    """
    log = toast.utils.Logger.get()
    matched_keys = {option: False for option in selection_rules}
    kept_paths_dict = {}
    for map_path, config_props in all_paths_dict.items():
        config_choices = config_props["filter_dict"]
        config_matches = True
        for option, requested_value in selection_rules.items():
            if option not in config_choices:
                continue
            matched_keys[option] = True
            if isinstance(requested_value, list):
                selected = config_choices[option] in requested_value
            else:
                selected = config_choices[option] == requested_value
            if not selected:
                config_matches = False
                break
        if config_matches:
            kept_paths_dict[map_path] = config_props
    for option, matched in matched_keys.items():
        if not matched:
            log.warning_rank(f"Filter option {option} matches no config", comm=comm)
    log.info_rank(f"After downselect {len(kept_paths_dict)} configs left", comm=comm) 
    return kept_paths_dict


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
        "--dry", 
        default=False,
        action="store_true",
        help="only do the search for files"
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
        "--invcov_pattern",
        default="filtered_invcov",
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

    parser.add_argument(
        "--selection_rules",
        required=False,
        default=None,
        help="YAML file of option values that configs must match to be included",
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


    log.info_rank(f"Running Optimize with {ntask} NPI tasks", comm=comm)
    prefix = f"{rank:04} : "

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    log.info_rank(f"Start of the workflow:  {mem}", comm=comm)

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

    first, all_paths_dict = load_first_guess(comm, args.outdir, input_map, args.mode)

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
    t0 = time()
    if all_paths_dict is None:
        all_paths_dict, all_obs = list_paths(comm, args.indir, args.map_pattern)
        log.info_rank(f"Took {time()-t0:.2f}s")
        t0 = time()
    if args.selection_rules is not None:
        # Ditch configs that do not match the requested filter choices
        if not os.path.isfile(args.selection_rules):
            msg = f"Filter file not found: {args.selection_rules}"
            log.error_rank(msg, comm=comm)
            raise RuntimeError(msg)
        with open(args.selection_rules, "r") as f:
            selection_rules = yaml.safe_load(f)
        if selection_rules is None:
            selection_rules = {}
        nconfigs_before = len(all_paths_dict)
        all_paths_dict = downselect_filter_configs(
            all_paths_dict, selection_rules, comm=comm
        )
        nconfigs_kept = len(all_paths_dict)
        if nconfigs_kept < nconfigs_before:
            log.info_rank(
                f"Filtered out {nconfigs_before - nconfigs_kept} of "
                f"{nconfigs_before} configs",
                comm=comm,
            )
            if all_obs is not None:
                all_obs = []
                for config_props in all_paths_dict.values():
                    if config_props["oid"] not in all_obs:
                        all_obs.append(config_props["oid"])
        else:
            log.info_rank(f"Kept all {nconfigs_before} configs", comm=comm)

    mapcache.load()
    if not mapcache.loaded:
        if comm is None or comm.rank == 0:
            # Check that all listed maps exist
            missing_dirs = ""
            missing_files = ""
            for map_path in all_paths_dict:
                folder = "/".join(map_path.split("/")[:-1])
                if not os.path.isdir(folder):
                    missing_dirs += f"{map_path}\n"
                if not os.path.isdir(folder.replace(args.indir, args.indir_tf)):
                    missing_dirs += f"{folder.replace(args.indir, args.indir_tf)}\n"
                for fname in (map_path,
                              map_path.replace(args.map_pattern, args.invcov_pattern),
                              map_path.replace(args.indir, args.indir_tf),
                              map_path.replace(args.indir, args.indir_tf).replace(args.map_pattern, args.invcov_pattern)):

                    if not os.path.isfile(fname):
                        missing_files += f"{fname}\n"

            if len(missing_dirs) != 0:
                msg = f"ERROR: following folders are not available on disk:\n{missing_dirs}"
                log.error(msg)
                raise RuntimeError(msg)
            if len(missing_files) != 0:
                msg = f"ERROR: following files could not be found on disk:\n{missing_files}"
                log.error(msg)
                raise RuntimeError(msg)
        if comm is not None:
            comm.Barrier()
        mapcache.load_maps(list(all_paths_dict.keys()))
        mapcache.save()
    if comm is not None:
        comm.Barrier()
    cache = mapcache.to_dict()
    if args.selection_rules is not None:
        # A cache loaded from disk may contain ditched configs
        cache = {
            map_path: cache_entry
            for map_path, cache_entry in cache.items()
            if map_path in all_paths_dict
        }

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    log.info_rank(f"After loading map cache:  {mem}", comm=comm)
    if args.dry:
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
            all_paths_dict,
            input_map,
            args.mode,
            args.wbin,
            args.score_function,
            args.nflip,
        )
        save_first_guess(comm, args.outdir, first, all_paths_dict)

    first.prefix = prefix
    first.outdir = args.outdir

    if rank == 0:
        nobs = len(first.observations)
        nobs_task = int(nobs / ntask)
        if nobs_task * ntask < nobs:
            nobs_task += 1
        log.info(
            f"There are {nobs} wafer observations, {ntask} tasks and {nobs/ntask} "
            f"observations per task."
        )
        ntask_use = int(nobs / nobs_task)
        if ntask_use * nobs_task < nobs:
            ntask_use += 1
        ntask_idle = ntask - ntask_use
        log.info(f"There will be {ntask_idle} tasks with no observations.")

    current = first
    fitness = [current.fitness()]

    mem = memreport(msg="(whole node)", comm=comm, silent=True)
    log.info_rank(f"Before iterations:  {mem}", comm=comm)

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
            all_paths_dict,
            input_map,
            args.sampling_mode,
            args.band,  # temporary
            args.wbin,
            args.score_function,
            args.hybridize,
        )
        if next_ is None or next_.name == current.name:
            if args.sampling_mode == "step":
                log.info_rank(
                    f"Failed to improve fitness with steps, switching to "
                    f"full optimization",
                    comm=comm,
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
