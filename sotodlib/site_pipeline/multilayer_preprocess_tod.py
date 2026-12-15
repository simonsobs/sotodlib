import os
import yaml
import time
import logging
from typing import Optional, Union, Callable, List
import numpy as np
import argparse
import traceback
from typing import Optional
from sotodlib.utils.procs_pool import get_exec_env
import h5py
import copy
from tqdm import tqdm
from sotodlib.coords import demod as demod_mm
from sotodlib.hwp import hwp_angle_model
from sotodlib import core
from sotodlib.site_pipeline.jobdb import JobManager, JState
from sotodlib.preprocess import _Preprocess, Pipeline, processes
import sotodlib.preprocess.preprocess_util as pp_util
from sotodlib.preprocess.archive import DEFAULT_BATCH_SIZE, PreprocessArchive
from sotodlib.preprocess.preprocess_util import PreprocessErrors
from sotodlib.site_pipeline.utils.pipeline import main_launcher
from sotodlib.site_pipeline.utils.obsdb import get_obslist


logger = pp_util.init_logger("preprocess")


def multilayer_preprocess_tod(obs_id: str,
                              configs_init: Union[str, dict],
                              configs_proc: Union[str, dict],
                              group: list,
                              verbosity: int = 0,
                              compress: bool = False,
                              overwrite: bool = False,
                              init_group_done: Optional[bool] = None,
                              proc_group_done: Optional[bool] = None):
    """Meant to be run as part of a batched script, this function calls the
    preprocessing pipeline a specific Observation ID and group combination
    and saves the results in the ManifestDb specified in the configs.

    Arguments
    ----------
    obs_id : str or ResultSet entry
        obs_id or obs entry that is passed to context.get_obs
    configs_init : str or dict
        Config file or loaded config dictionary for first layer database.
    configs_proc : str or dict
        Config file or loaded config dictionary for second layer database.
    group : list
        The group to be run.  For example, this might be ['ws0', 'f090']
        if ``group_by`` (specified by the subobs->use key in the preprocess
        config) is ['wafer_slot', 'wafer.bandpass'].
    verbosity : str
        The log level to use.  0 = error, 1 = warn, 2 = info, 3 = debug.
    compress : bool
        Whether or not to compress the preprocessing h5 files.
    overwrite : bool
         If True, overwrite contents of temporary h5 files.
    init_group_done, proc_group_done : bool or None
        Whether each db already has an entry for this group. If None, the db is
        opened to check.

    Returns
    -------
    out_dict_init : dict or None
        Dictionary output for init config from get_preproc_group_out_dict
        if preprocessing ran successfully for init layer or ``None`` if
        preprocessing was loaded or ``preproc_or_load_group`` failed.
    out_dict_proc : dict or None
        Dictionary output for proc config from get_preproc_group_out_dict
        if preprocessing ran successfully for proc layer or ``None`` if
        preprocessing was loaded, that layer was not run or loaded, or
        ``preproc_or_load_group`` failed.
    errors : tuple
        A tuple containing the error from PreprocessError, an error message,
        and the traceback. Each will be None if preproc_or_load_group finished
        successfully.
    """
    logger = pp_util.init_logger("preprocess", verbosity=verbosity)

    group_by = np.atleast_1d(configs_proc['subobs'].get('use', 'detset'))
    dets = {gb:gg for gb, gg in zip(group_by, group)}
    aman, out_dict_init, out_dict_proc, errors = pp_util.preproc_or_load_group(
        obs_id=obs_id,
        configs_init=configs_init,
        dets=dets,
        configs_proc=configs_proc,
        logger=logger,
        overwrite=overwrite,
        save_archive=False,
        compress=compress,
        init_group_done=init_group_done,
        proc_group_done=proc_group_done,
    )

    return out_dict_init, out_dict_proc, errors


def _check_init_jobdb(
    jdb,
    init_db,
    init_jobs_map,
    obs_id,
    group,
    group_by,
    overwrite=False,
):
    """
    Check if a job exists in the init jobdb.  Create it if it doesn't or open
    it if overwritting or it is not in the init db.

    Arguments
    ----------
    jdb : JobManager
        A preprocesing jobdb.
    init_db : ManifestDb or None
        Init preproc database.
    init_jobs_map : dict
        Mapping from jobdb tags to existing init jobs.
    obs_id : str
        The obs_id for jobdb entry.
    group : list
        The group for the jobdb entry.
    group_by : list
        Keys defining detector grouping (e.g. ["wafer", "band"]).
    overwrite : bool, optional
        Whether to reopen jobs even if they already exist in init_db.

    Returns
    -------
    failed_job : bool
        True if a failed job should be recorded as failed.
    job : jobdb.Job or None
        New job to add to init db. None if none are to be added.
    """
    # build tags
    tags = {'obs:obs_id': obs_id}
    for gb, g in zip(group_by, group):
        tags[f'dets:{gb}'] = g

    init_job = init_jobs_map.get(frozenset(tags.items()))

    # make job if it doesn't exist
    if init_job is None:
        tags["error"] = None
        init_job = jdb.create_job(
            jclass="init",
            tags=tags,
            commit=False,
            check_existing=False,
        )
        return False, init_job

    # if job is open, don't need to do anything
    if init_job.jstate not in (JState.done, JState.failed):
        return False, None

    # check whether this job exists in init_db
    found = True
    if init_job.jstate == JState.done and init_db is not None:
        x = init_db.inspect({'obs:obs_id': obs_id})
        found = any(
            [a[f'dets:{gb}'] for gb in group_by] == group
            for a in x
        )

    # reopen job if overwriting or missing from init_db
    if overwrite or not found:
        with jdb.locked(init_job) as j:
            j.jstate = "open"
            for _t in j._tags:
                if _t.key == "error":
                    _t.value = None
        return False, None

    # otherwise mark job as failed so we don't rerun it
    if init_job.jstate == JState.failed:
        return True, None

    return False, None


def _main(executor: Union["MPICommExecutor", "ProcessPoolExecutor"],
          as_completed_callable: Callable,
          configs_init: str,
          configs_proc: str,
          query: str = '',
          obs_id: Optional[str] = None,
          overwrite: bool = False,
          min_ctime: Optional[int] = None,
          max_ctime: Optional[int] = None,
          update_delay: Optional[int] = None,
          tags: Optional[str] = None,
          planet_obs: bool = False,
          verbosity: int = 0,
          nproc: int = 4,
          compress: bool = False,
          run_from_jobdb: bool = False,
          raise_error: bool = False,
          pb_path: Optional[str] = None):

    tqdm.monitor_interval = 0

    configs_init, context_init = pp_util.get_preprocess_context(configs_init)
    configs_proc, context_proc = pp_util.get_preprocess_context(configs_proc)

    logger = pp_util.init_logger("preprocess", verbosity=verbosity)

    # jobdb
    jobdb_path, jdb_batch_size = pp_util.get_jobdb_config(configs_proc)
    if jobdb_path is not None:
        jdb = JobManager(sqlite_file=jobdb_path)
    elif run_from_jobdb:
        raise ValueError(f"Need a jobdb if using it to make a run_list.")

    if jobdb_path is not None and run_from_jobdb:
        if not overwrite:
            job_list = jdb.get_jobs("proc", jstate=JState.open)
        else:
            job_list = jdb.get_jobs("proc")
        obs_list = list(set([j.tags['obs:obs_id'] for j in job_list]))
        if len(obs_list) == 0:
            logger.warning(f"No open jobs in jobdb.")
            return
    else:
        obs_list = get_obslist(context_proc, query=query, obs_id=obs_id,
                            min_ctime=min_ctime, max_ctime=max_ctime,
                            update_delay=update_delay, tags=tags,
                            planet_obs=planet_obs)

        obs_list = [obs['obs_id'] for obs in obs_list]

        if len(obs_list) == 0:
            logger.warning(f"No observations returned from query: {query}")
            return

    group_by = np.atleast_1d(configs_proc['subobs'].get('use', 'detset'))
    run_list = []

    # On errors the last one is closed first, so that init is published before proc
    with PreprocessArchive(configs_proc, group_by, subdir="temp_proc",
                           logger=logger) as proc_archive, \
         PreprocessArchive(configs_init, group_by, logger=logger) as init_archive:
        init_db = None if overwrite else init_archive.db

        if jobdb_path is not None:
            pp_util.clear_stale_jobdb_locks(jdb, logger)
            # get init jobs
            new_init_jobs = []
            init_jobs = jdb.get_jobs(jclass="init")
            init_jobs_map = {
                frozenset({k: v for k, v in j.tags.items() if k != 'error'}.items()): j
                for j in init_jobs
            }

        if not run_from_jobdb:
            obs_groups = []
            futures = []
            futures_dict = {}
            for obs_id in obs_list:
                futures.append(executor.submit(pp_util.get_groups, obs_id, configs_proc))
                futures_dict[futures[-1]] = obs_id

            for future in tqdm(as_completed_callable(futures), total=len(futures),
                               desc="building run list from obs list"):
                obs_id = futures_dict[future]
                _, groups, get_groups_err = future.result()

                if get_groups_err[0] is not None:
                    logger.error(f"get_groups failed for {obs_id}: {get_groups_err}")

                # add results left by an interrupted run, or delete them if overwriting
                for group in groups:
                    init_archive.recover(obs_id, group, remove=overwrite)
                    proc_archive.recover(obs_id, group, remove=overwrite)
                    if 'NC' not in group:
                        obs_groups.append((obs_id, group))

            # init first, because proc results are useless without it
            init_archive.publish(raise_error=True)
            proc_archive.publish(raise_error=True)

            for obs_id, group in obs_groups:
                if not overwrite and proc_archive.has(obs_id, group):
                    continue
                failed_job = False
                if jobdb_path is not None:
                    failed_job, new_init_job = _check_init_jobdb(
                                                    jdb,
                                                    init_db,
                                                    init_jobs_map,
                                                    obs_id,
                                                    group,
                                                    group_by,
                                                    overwrite=False,
                                                )
                    if new_init_job:
                        new_init_jobs.append(new_init_job)

                if not failed_job or overwrite:
                    run_list.append((obs_id, group))

            # filter by jobdb status
            if jobdb_path is not None:
                jdb.commit_jobs(new_init_jobs)

                run_list = pp_util.filter_preproc_runlist_by_jobdb(
                    jdb=jdb,
                    jclass="proc",
                    db=None if overwrite else proc_archive.db,
                    run_list=run_list,
                    group_by=group_by,
                    overwrite=overwrite,
                    logger=logger
                )
        else:
            job_groups = [
                (job, job.tags["obs:obs_id"], [job.tags['dets:'+g] for g in group_by])
                for job in job_list
            ]
            for _, obs_id, group in job_groups:
                init_archive.recover(obs_id, group, remove=overwrite)
                proc_archive.recover(obs_id, group, remove=overwrite)
            # init first, because proc results are useless without it
            init_archive.publish(raise_error=True)
            proc_archive.publish(raise_error=True)

            for job, obs_id, group in job_groups:
                if overwrite:
                    with jdb.locked(job) as j:
                        j.jstate = JState.open
                        for _t in j._tags:
                            if _t.key == "error":
                                _t.value = None
                elif proc_archive.has(obs_id, group):
                    # published by a run that stopped before updating the jobdb
                    with jdb.locked(job) as j:
                        j.jstate = JState.done
                    continue

                failed_job, new_init_job = _check_init_jobdb(
                                                jdb,
                                                init_db,
                                                init_jobs_map,
                                                obs_id,
                                                group,
                                                group_by,
                                                overwrite=False,
                                            )
                if new_init_job:
                    new_init_jobs.append(new_init_job)

                if not failed_job or overwrite:
                    run_list.append((obs_id, group))

            jdb.commit_jobs(new_init_jobs)

        if len(run_list) == 0:
            logger.info("Nothing to run")
            return
        logger.info(f'Run list created with {len(run_list)} obsid groups')

        futures = []
        futures_dict = {}
        obs_errors = {}

        for r in run_list:
            futures.append(
                executor.submit(multilayer_preprocess_tod,
                    obs_id=r[0],
                    configs_init=configs_init,
                    configs_proc=configs_proc,
                    group=r[1],
                    verbosity=verbosity,
                    compress=compress,
                    overwrite=overwrite,
                    init_group_done=not overwrite and init_archive.has(*r),
                    # groups already in the proc db were dropped from the run list
                    proc_group_done=False,
                )
            )

            futures_dict[futures[-1]] = (r[0], r[1])
            if r[0] not in obs_errors:
                obs_errors[r[0]] = []

        total = len(futures)

        # publish results, and then update the jobdb, every batch_size groups
        batch_size = configs_proc['archive'].get('batch_size', DEFAULT_BATCH_SIZE)
        job_updates = []

        if jobdb_path is not None:
            # get jobs up front since it is faster
            init_jobs = jdb.get_jobs(jclass="init", jstate=JState.open)
            tags_to_job_init = {
                frozenset({k: v for k, v in j.tags.items() if k != 'error'}.items()): j
                for j in init_jobs
            }

            proc_jobs = jdb.get_jobs(jclass="proc", jstate=JState.open)
            tags_to_job_proc = {
                frozenset({k: v for k, v in j.tags.items() if k != 'error'}.items()): j
                for j in proc_jobs
            }

        pb_name = os.path.join(pb_path or '', f"pb_{str(int(time.time()))}.txt")
        try:
            with open(pb_name, 'w') as f:
                for n_done, future in enumerate(
                        tqdm(as_completed_callable(futures), total=total,
                             desc="multilayer_preprocess_tod", file=f,
                             miniters=max(1, total // 100)), start=1):
                    obs_id, group = futures_dict[future]
                    try:
                        out_dict_init, out_dict_proc, errors = future.result()
                        obs_errors[obs_id].append({'group': group, 'error': errors[0]})
                        logger.info(f"{obs_id}: {group} extracted successfully")
                    except Exception as e:
                        errmsg, tb = PreprocessErrors.get_errors(e)
                        logger.error(f"Executor Future Result Error for {obs_id}: {group}:\n{errmsg}\n{tb}")
                        obs_errors[obs_id].append({'group': group, 'error': PreprocessErrors.ExecutorFutureError})
                        out_dict_init = None
                        out_dict_proc = None
                        errors = (PreprocessErrors.ExecutorFutureError, errmsg, tb)

                    futures.remove(future)

                    failed = errors[0] not in (None, PreprocessErrors.LoadSuccess)
                    # None if the first layer was loaded or failed
                    if out_dict_init is not None:
                        init_archive.add(out_dict_init)
                    if out_dict_proc is not None:
                        proc_archive.add(out_dict_proc)
                    if failed:
                        pp_util.log_preprocess_error(errors, (obs_id, group), configs_proc)

                    if jobdb_path is not None:
                        tags = {}
                        tags["obs:obs_id"] = obs_id
                        for gb, g in zip(group_by, group):
                            tags['dets:' + gb] = g

                        # get both init and proc
                        for tags_to_job in (tags_to_job_init, tags_to_job_proc):
                            job = tags_to_job.get(frozenset(tags.items()))
                            if job is not None:
                                job_updates.append({
                                    "job": job,
                                    "error": errors[0] if failed else None,
                                    "jstate": JState.failed if failed else JState.done,
                                })

                    # init first, because proc results are useless without it, and a job
                    # is done only once its result is published
                    if (n_done % batch_size == 0 and init_archive.publish()
                            and proc_archive.publish()
                            and len(job_updates) >= jdb_batch_size):
                        pp_util.update_jobdb(jdb, job_updates)
                        job_updates = []
        finally:
            # also when the loop stops early
            init_archive.publish(raise_error=True)
            proc_archive.publish(raise_error=True)
            if job_updates:
                pp_util.update_jobdb(jdb, job_updates)

    logger.info(
        pp_util.summarize_preprocess_errors(obs_errors, run_list, raise_error)
    )


def get_parser(parser=None):
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument('configs_init', help="Preprocessing Configuration File for first layer database")
    parser.add_argument('configs_proc', help="Preprocessing Configuration File for second layer database")
    parser.add_argument(
        '--query',
        help="Query to pass to the observation list. Use \\'string\\' to "
             "pass in strings within the query.",
        type=str
    )
    parser.add_argument(
        '--obs-id',
        help="obs-id of particular observation if we want to run on just one"
    )
    parser.add_argument(
        '--overwrite',
        help="If true, overwrites existing entries in the database",
        action='store_true',
    )
    parser.add_argument(
        '--min-ctime',
        help="Minimum timestamp for the beginning of an observation list",
    )
    parser.add_argument(
        '--max-ctime',
        help="Maximum timestamp for the beginning of an observation list",
    )
    parser.add_argument(
        '--update-delay',
        help="Number of days (unit is days) in the past to start observation list.",
        type=int
    )
    parser.add_argument(
        '--tags',
        help="Observation tags. Ex: --tags 'jupiter' 'setting'",
        nargs='*',
        type=str
    )
    parser.add_argument(
        '--planet-obs',
        help="If true, takes all planet tags as logical OR and adjusts related configs",
        action='store_true',
    )
    parser.add_argument(
        '--verbosity',
        help="increase output verbosity. 0:Error, 1:Warning, 2:Info(default), 3:Debug",
        default=2,
        type=int
    )
    parser.add_argument(
        '--nproc',
        help="Number of parallel processes to run on.",
        type=int,
        default=4
    )
    parser.add_argument(
        '--compress',
        help="Compress preprocessing database.",
        action='store_true',
        default=False
    )
    parser.add_argument(
        '--run-from-jobdb',
        help="If True, use open jobs in jobdb as the run_list.",
        default=False,
        action='store_true',
    )
    parser.add_argument(
        '--raise-error',
        help="Raise an error upon completion if any obsids or groups fail.",
        action='store_true',
    )
    parser.add_argument(
        '--pb-path',
        help="Path to where to save progress bar.",
        type=str,
        default=None
    )
    return parser


def main(configs_init: str,
         configs_proc: str,
         query: str = '',
         obs_id: Optional[str] = None,
         overwrite: bool = False,
         min_ctime: Optional[int] = None,
         max_ctime: Optional[int] = None,
         update_delay: Optional[int] = None,
         tags: Optional[List[str]] = None,
         planet_obs: bool = False,
         verbosity: int = 0,
         compress: bool = False,
         nproc: int = 4,
         run_from_jobdb: bool = False,
         raise_error: bool = False,
         pb_path: Optional[str] = None):

    rank, executor, as_completed_callable = get_exec_env(nproc)
    if rank == 0:
        _main(executor=executor,
              as_completed_callable=as_completed_callable,
              configs_init=configs_init,
              configs_proc=configs_proc,
              query=query,
              obs_id=obs_id,
              overwrite=overwrite,
              min_ctime=min_ctime,
              max_ctime=max_ctime,
              update_delay=update_delay,
              tags=tags,
              planet_obs=planet_obs,
              verbosity=verbosity,
              nproc=nproc,
              compress=compress,
              run_from_jobdb=run_from_jobdb,
              raise_error=raise_error,
              pb_path=pb_path)


if __name__ == '__main__':
    main_launcher(main, get_parser)
