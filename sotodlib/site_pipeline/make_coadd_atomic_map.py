from argparse import ArgumentParser
import numpy as np
import os
import yaml
import traceback
import sqlite3
import tempfile
import datetime as dt
from dateutil.relativedelta import relativedelta
from typing import Literal, Union, Dict, Any, Optional, Tuple, List

from sotodlib import mapmaking
from sotodlib.core import Context
from sotodlib.site_pipeline.utils.logging import init_logger
from sotodlib.site_pipeline.utils.pipeline import main_launcher
from pixell import utils as putils


class CoaddAtomicConfig:
    """
    Class to configure make-coadd-atomic-map
    
    Arguments
    ---------
    platform : str
        Telescope platform. Choices: ["satp1", "satp2", "satp3", "lat"]
    interval : str
        Interval to group atomic maps for coadding.
        Choices: ["daily", "weekly", "monthly", "depth-1"]
        "depth-1" groups atomic maps whose observations share the same
        scanning pattern (elevation, azimuth center and throw) into the same
        map, following sotodlib.mapmaking.obs_grouping.
    start_time : str
        Start time for querying atomic maps, in format "%Y-%m-%dT%H:%M:%S%z"
        Example: "2025-08-19T12:00:00+00:00"
    stop_time : str
        Stop time for querying atomic maps, in same format as start_time.
    start_weekday : int
        Starting weekday for "weekly" interval. Integers ranging from 0 to 6,
        where Monday = 0, Sunday = 6.
    atomic_db : str
        Path to input atomic maps database.
    output_db : str
        Path to output coadded maps database.
    bands : List[str]
        List of bands to coadd, where '+' combines both bands.
        Choices: ["f090", "f150", "f090+f150"]
    split_labels : str
        Split labels from atomic map files. Can be "split1+split2" which
        will be combined into "full".
    geom_file_prefix : str
        Prefix path to geometry file, omitting the band.
    unit : str
        Temperature unit.
    overwrite : bool
        Set to True to re-run coadding and overwrite database if time interval
        found in database.
    output_root : str
        Path to directory for output map files.
    plot : bool
        Set to True to also output PNG plots when writing maps.
    context : str
        Path to context file. Required for "depth-1", where the obsdb is
        used to get the scanning parameters of each observation.
    min_dur : float
        Minimum obs duration in seconds for "depth-1" grouping. Default 120.
    """
    def __init__(
        self,
        platform: Literal["satp1", "satp2", "satp3", "lat"],
        interval: Literal["daily", "weekly", "monthly", "depth-1"],
        start_time: Union[dt.datetime, float, str],
        stop_time: Union[dt.datetime, float, str, None] = None,
        start_weekday: int = 6,
        atomic_db: str = None,
        output_db: str = None,
        bands: List[str] = ["f090", "f150", "f090+f150"],
        split_labels: List[str] = ["full"],
        geom_file_prefix: str = None,
        unit: str = 'K',
        overwrite: bool = False,
        output_root: str = None,
        plot: bool = False,
        context: str = None,
        min_dur: float = None,
    ) -> None:
        self.platform: Literal["satp1", "satp2", "satp3", "lat"] = platform
        self.interval = interval
        self.atomic_db = atomic_db
        self.output_db = output_db
        self.bands = bands
        self.split_labels = split_labels
        self.geom_file_prefix = geom_file_prefix
        self.unit = unit
        self.overwrite = overwrite
        self.output_root = output_root
        self.plot = plot
        self.context = context
        self.min_dur = min_dur
        
        def convert_to_datetime(
            time: Union[dt.datetime, float, str, None],
        ) -> dt.datetime:
            if isinstance(time, type(None)):
                return dt.datetime.now(tz=dt.timezone.utc)
            if isinstance(time, str):
                return dt.datetime.fromisoformat(time)
            elif isinstance(time, (int, float)):
                return dt.datetime.fromtimestamp(time)
            elif isinstance(time, dt.datetime):
                return time
            else:
                raise Exception(f"Could not convert type {type(time)} to datetime")
                
        self.start_time = convert_to_datetime(start_time)
        self.stop_time = convert_to_datetime(stop_time)
        self.time_intervals: List[Tuple[dt.datetime, dt.datetime]] = []
        # For depth-1, list of obs_ids for each element of time_intervals
        self.obs_groups: List[Optional[List[str]]] = []
        if self.interval == "depth-1":
            self.time_intervals, self.obs_groups = get_depth1_groups(
                self.atomic_db, self.context, self.platform, self.start_time,
                self.stop_time, min_dur=self.min_dur)
            return
        time_of_day = dt.time(self.start_time.hour, self.start_time.minute, self.start_time.second, tzinfo=self.start_time.tzinfo)
        if self.interval == "daily":
            delta = dt.timedelta(days=1)
        elif self.interval == "weekly":
            current_weekday = self.start_time.weekday()
            days_offset = (current_weekday - start_weekday) % 7
            aligned_date = (self.start_time - dt.timedelta(days=days_offset)).date()
            self.start_time = dt.datetime.combine(aligned_date, time_of_day, tzinfo=self.start_time.tzinfo)
            delta = dt.timedelta(weeks=1)
        elif self.interval == "monthly":
            aligned_date = dt.date(self.start_time.year, self.start_time.month, 1)
            self.start_time = dt.datetime.combine(aligned_date, time_of_day, tzinfo=self.start_time.tzinfo)
            delta = relativedelta(months=1)
        start: dt.datetime = self.start_time
        self.time_intervals = []
        now = dt.datetime.now(tz=dt.timezone.utc)
        while start < self.stop_time:
            stop: dt.datetime = start + delta
            if stop > now - dt.timedelta(hours=1):
                # Give a buffer of 1 hour to compile report for previous interval
                break
            self.time_intervals.append((start, stop))
            self.obs_groups.append(None)
            start += delta
            
    @classmethod
    def from_yaml(cls, path) -> "CoaddAtomicConfig":
        with open(path, "r") as f:
            return CoaddAtomicConfig(**yaml.safe_load(f))


def get_depth1_groups(atomic_db, context, platform, start_time, stop_time,
                      min_dur=None):
    """
    Take the list of obs with valid atomic maps between start_time and
    stop_time and pass it to the depth-1 obs grouping
    (mapmaking.build_obslists with mode='depth_1') to get which obs belong
    to the same depth-1 map. Returns the list of (start, stop) of each
    depth-1 period and the matching list of obs_ids in each of them.
    """
    if context is None:
        raise ValueError("A context file is required for the depth-1 interval")
    conn = sqlite3.connect(atomic_db)
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT obs_id FROM atomic WHERE telescope = ? "
                "AND ctime >= ? AND ctime < ? AND valid=1",
                (platform, start_time.timestamp(), stop_time.timestamp(),))
    ids = [row[0] for row in cur.fetchall()]
    conn.close()
    if len(ids) == 0:
        return [], []
    # Pass the obs list as a file with one obs_id per line, which
    # build_obslists accepts as query; an "obs_id in (...)" string would be
    # too long for get_ids, which first tries to open the query as a file.
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as f:
        f.write("\n".join(ids) + "\n")
        f.flush()
        # per_tube=True so the keys are (pid, tube, band); we only need the pid
        obslists, obskeys, periods, obs_infos = mapmaking.build_obslists(
            Context(context), f.name, mode='depth_1', per_tube=True,
            min_dur=min_dur)
    groups = {}
    for key in obskeys:
        groups.setdefault(key[0], set()).update(o[0] for o in obslists[key])
    obs_start = dict(zip(obs_infos.obs_id, obs_infos.timestamp))
    now = dt.datetime.now(tz=dt.timezone.utc).timestamp()
    intervals, obs_groups = [], []
    for pid in sorted(groups):
        if pid < 0:
            continue # obs outside any depth-1 period
        start, stop = periods[pid]
        if stop > now - 3600:
            # Give a buffer of 1 hour, the depth-1 map may not be complete
            continue
        # Obs are assigned to periods by mid time, so the first obs may start
        # before the period. Floor start, since the atomic ctime is the
        # floored obs timestamp.
        start = np.floor(min(start, min(obs_start[o] for o in groups[pid])))
        intervals.append((dt.datetime.fromtimestamp(start, tz=dt.timezone.utc),
                          dt.datetime.fromtimestamp(stop, tz=dt.timezone.utc)))
        obs_groups.append(sorted(groups[pid]))
    return intervals, obs_groups


def main(config_file: str, verbosity: int) -> None:
    logger = init_logger("make_coadd_atomic_map", verbosity=verbosity)
    cfg = CoaddAtomicConfig.from_yaml(config_file)
    logger.info(f"Setup {cfg.interval} intervals")
    logger.debug(cfg.time_intervals)
    
    putils.mkdir(cfg.output_root)

    logger.info(f"Database initialized at {cfg.output_db}")
    init_output_db(cfg.output_db, cfg.interval)

    for (start_time, stop_time), obs_ids in zip(cfg.time_intervals, cfg.obs_groups):
        time_str = mapmaking.coadd_mapmaker.get_time_str(start_time, stop_time, cfg.interval)
        logger.info(f"Coadding interval {time_str}")

        for band in cfg.bands:
            for split_label in cfg.split_labels:
                logger.info(f'Coadding band {band} and split label {split_label}')
                try:
                    success, err = mapmaking.make_coadd_map(cfg.atomic_db, cfg.output_root,
                                                       cfg.output_db, band, cfg.platform, 
                                                       split_label, start_time, stop_time, 
                                                       cfg.interval, cfg.geom_file_prefix, 
                                                       overwrite=cfg.overwrite, unit=cfg.unit,
                                                       obs_ids=obs_ids,
                                                       logger=logger, plot=cfg.plot)
                    if not success:
                        logger.warning(err)
                except Exception as e:
                    tb = ''.join(traceback.format_tb(e.__traceback__))
                    logger.error(f"Failed to coadd map for {time_str}, {band}: {tb} {e}")
    return True

def init_output_db(output_db, interval):
    conn = sqlite3.connect(output_db)
    cur = conn.cursor()
    create_stmt = f'''
        CREATE TABLE IF NOT EXISTS [{interval}] (
            telescope TEXT,
            freq_channel TEXT,
            split_label TEXT,
            prefix_path TEXT,
            geom_file_path TEXT,
            obslist TEXT,
            start_time FLOAT,
            stop_time FLOAT,
            PRIMARY KEY (telescope, freq_channel, split_label, prefix_path, geom_file_path, obslist, start_time, stop_time)
        )
    '''
    cur.execute(create_stmt)
    conn.commit()
    conn.close()


def get_parser(parser: Optional[ArgumentParser] = None) -> ArgumentParser:
    if parser is None:
        p = ArgumentParser()
    else:
        p = parser
    p.add_argument(
        "--config-file", type=str, help="yaml file with configuration."
    )
    p.add_argument(
        '--verbosity',
        help="increase output verbosity. 0:Error, 1:Warning, 2:Info(default), 3:Debug",
        default=2,
        type=int
    )
    return p

if __name__ == '__main__':
    main_launcher(main, get_parser)
