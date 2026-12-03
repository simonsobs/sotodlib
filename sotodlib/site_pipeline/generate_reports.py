from sotodlib.core import Context
from sotodlib.utils.procs_pool import get_exec_env
from sotodlib.mapmaking.utils import downsample_obs
from sotodlib import coords
from pixell import enmap, enplot
from sotodlib.qa.quality_reports.report_data import ReportData, ReportDataConfig, load_hkdb, get_and_merge_apex_pwv
from sotodlib.site_pipeline.utils.pipeline import main_launcher
from sotodlib.site_pipeline.utils.logging import init_logger
from typing import Literal, Union, Dict, Any, Optional, Tuple, List, Callable
import numpy as np
import datetime as dt
import os
import json
from pathlib import Path
from sotodlib.qa.quality_reports import plots
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader
import sys
import yaml
import argparse
import traceback
from tqdm.auto import tqdm
from dateutil.relativedelta import relativedelta
from importlib import reload
reload(plots)


logger = init_logger('generate_reports', 'generate-reports: ')


def generate_coverage_map(
    ctx_path: str,
    obs_id: str,
    map_res_arcmin: float = 10.0,
):
    """
    Load an obs_id and generate a hits map with pixell.
    """
    ctx = Context(ctx_path)
    res = map_res_arcmin / 60.0 * coords.DEG

    geom = enmap.fullsky_geometry(res=res, proj='car')
    aman = ctx.get_obs(obs_id, no_signal=True)
    aman.restrict("dets", np.isfinite(aman.focal_plane.gamma))
    aman = downsample_obs(aman, 100, skip_signal=True)
    aman.restrict("dets", aman.dets.vals[::10])
    p = coords.P.for_tod(aman, geom=geom, comps='T')
    w = p.to_weights(aman)

    return w


def parse_range(folder_name):
    try:
        start, end = folder_name.split("_")
        return dt.datetime.strptime(start, "%Y%m%d"), dt.datetime.strptime(end, "%Y%m%d")
    except Exception:
        return None, None


def create_manifest(base_dir: str, output_file: str):
    manifest = []

    for cadence in ["weekly", "monthly"]:
        parent = os.path.join(base_dir, cadence)

        if not os.path.isdir(parent):
            continue

        entries = []
        candidates = []

        for folder_name in sorted(os.listdir(parent), reverse=True):
            folder_path = os.path.join(parent, folder_name)

            if not os.path.isdir(folder_path):
                continue

            report_path = os.path.join(folder_path, "report.html")

            if not os.path.isfile(report_path):
                continue

            rel_path = os.path.relpath(
                report_path,
                start=base_dir,
            ).replace(os.sep, "/")


            entries.append({
                "label": f"{cadence} / {folder_name}",
                "rel_path": rel_path,
            })

            start, end = parse_range(folder_name)

            if end is not None:
                candidates.append(
                    (end, start, rel_path)
                )

        if candidates:
            _, _, latest_path = max(candidates)

            entries.insert(0, {
                "label": f"{cadence} / latest",
                "rel_path": latest_path,
            })

        manifest.extend(entries)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


class GenerateReportConfig:
    def __init__(
        self,
        platform: Literal["satp1", "satp2", "satp3", "lat"],
        site_url: str,
        report_interval: Literal["range", "daily", "weekly", "monthly"],
        start_time: Union[dt.datetime, int, float, str],
        output_root: str,
        data_config: Dict[str, Any],
        stop_time: Union[dt.datetime, int, float, str, None] = None,
        overwrite_html: bool = False,
        overwrite_data: bool = False,
        overwrite_cov_map: bool = False,
        skip_html: bool = False,
        template_dir: Optional[str] = None,
        make_html_index: bool = False,
        good_pwv_lim: float = 3.0,
        map_res_arcmin: float = 10.0,
    ) -> None:
        self.platform: Literal["satp1", "satp2", "satp3", "lat"] = platform
        self.site_url: str = site_url
        self.report_interval = report_interval

        def convert_to_datetime(
            time: Union[dt.datetime, int, float, str, None],
        ) -> dt.datetime:
            if time is None:
                return dt.datetime.now(tz=dt.timezone.utc)

            if isinstance(time, (int, float)):
                return dt.datetime.fromtimestamp(
                    time,
                    tz=dt.timezone.utc,
                )

            if isinstance(time, str):
                time = dt.datetime.fromisoformat(time)

            if isinstance(time, dt.datetime):
                if time.tzinfo is None:
                    return time.replace(tzinfo=dt.timezone.utc)
                return time.astimezone(dt.timezone.utc)

            raise Exception(f"Could not convert type {type(time)} to datetime")

        self.start_time = convert_to_datetime(start_time)
        self.stop_time = convert_to_datetime(stop_time)
        self.output_root = output_root
        self.overwrite_html = overwrite_html
        self.overwrite_data = overwrite_data
        self.overwrite_cov_map = overwrite_cov_map
        self.template_dir = template_dir
        self.data_config = data_config
        self.skip_html = skip_html
        self.make_html_index = make_html_index
        self.good_pwv_lim = good_pwv_lim
        self.map_res_arcmin = map_res_arcmin

        self.time_intervals: List[Tuple[dt.datetime, dt.datetime]] = []
        if self.report_interval == "range":
            self.time_intervals.append((self.start_time, self.stop_time))
        else:
            if self.report_interval == "daily":
                delta = dt.timedelta(days=1)
            if self.report_interval == "weekly":
                delta = dt.timedelta(weeks=1)
            elif self.report_interval == "monthly":
                delta = relativedelta(months=1)
            else:
                raise ValueError(
                    f"Invalid report_interval: {self.report_interval}"
                )
            start: dt.datetime = self.start_time
            self.time_intervals = []
            now = dt.datetime.now(tz=dt.timezone.utc)
            while start < self.stop_time:
                stop: dt.datetime = start + delta
                if stop > now - dt.timedelta(hours=1):
                    # Give a buffer of 1 hour to compile report for previous interval
                    break
                self.time_intervals.append((start, stop))
                start += delta

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerateReportConfig":
        return GenerateReportConfig(**data)

    @classmethod
    def from_yaml(cls, path: str) -> "GenerateReportConfig":
        with open(path, "r") as f:
            return GenerateReportConfig(**yaml.safe_load(f))


def _main(
    cfg: str,
    executor: Union["MPICommExecutor", "ProcessPoolExecutor"],
    as_completed_callable: Callable,
    start_time: Optional[Union[dt.datetime, float, str]] = None,
    stop_time: Optional[Union[dt.datetime, float, str]] = None,
    report_interval: Optional[str] = None,
    overwrite_html: Optional[bool] = None,
    overwrite_data: Optional[bool] = None,
    overwrite_cov_map: Optional[bool] = None,
    load_source_footprints: Optional[bool] = None,
    make_cov_map: Optional[bool] = None,
    map_res_arcmin: Optional[float] = None,
) -> None:

    with open(cfg, "r") as f:
        cfg = yaml.safe_load(f)

    # CLI overrides
    if start_time is not None:
        cfg["start_time"] = start_time

    if stop_time is not None:
        cfg["stop_time"] = stop_time

    if report_interval is not None and report_interval in ["range", "daily", "weekly", "monthly"]:
        cfg["report_interval"] = report_interval

    if overwrite_html is not None:
        cfg["overwrite_html"] = overwrite_html

    if overwrite_data is not None:
        cfg["overwrite_data"] = overwrite_data

    if overwrite_cov_map is not None:
        cfg["overwrite_cov_map"] = overwrite_cov_map

    if load_source_footprints is not None:
        cfg["data_config"]["load_source_footprints"] = load_source_footprints

    if make_cov_map is not None:
        cfg["data_config"]["make_cov_map"] = make_cov_map

    if map_res_arcmin is not None:
        cfg["map_res_arcmin"] = map_res_arcmin

    cfg = GenerateReportConfig.from_dict(cfg)

    base_path = os.path.join(cfg.output_root, cfg.report_interval)

    n_failed = 0

    for start_time, stop_time in tqdm(
        cfg.time_intervals,
        total=len(cfg.time_intervals),
        desc="Running Interval"
    ):
        time_str = f"{start_time:%Y%m%d}_{stop_time:%Y%m%d}"
        subdir = os.path.join(base_path, time_str)
        report_file = os.path.join(subdir, "report.html")
        data_file = os.path.join(subdir, "data.h5")
        map_fits_file = os.path.join(subdir, "cov.fits")
        map_png_file = os.path.join(subdir, "cov.png")

        data_cfg = ReportDataConfig(
            start_time=start_time,
            stop_time=stop_time,
            platform=cfg.platform,
            site_url=cfg.site_url,
            logger=logger,
            **cfg.data_config,
        )

        longterm_path = None
        longterm_data = None

        if not os.path.exists(subdir):
            os.makedirs(subdir)

        try:
            if not os.path.exists(data_file) or cfg.overwrite_data:
                data: ReportData = ReportData.build(data_cfg)
                data.save(data_file)
            else:
                data = ReportData.load(data_file)
                try:
                    hkdb_data = load_hkdb(data_cfg)
                except Exception as e:
                    hkdb_data = None

                if hkdb_data is not None and "env-radiometer-class.pwvs.pwv" in hkdb_data.keys():
                    toco_pwv = hkdb_data["env-radiometer-class.pwvs.pwv"]
                else:
                    toco_pwv = None

                data.pwv = get_and_merge_apex_pwv(data_cfg, toco_pwv)

            if data_cfg.make_cov_map:
                if not os.path.exists(map_fits_file) or cfg.overwrite_cov_map:
                    logger.info("Generating new coverage map")
                    cmb_obs_list = [o for o in data.obs_list if o.obs_subtype == "cmb"]

                    futures = []
                    for o in cmb_obs_list:
                        futures.append(executor.submit(
                                generate_coverage_map,
                                data.cfg.ctx_path,
                                o.obs_id,
                                cfg.map_res_arcmin))

                    total = len(futures)
                    for future in tqdm(as_completed_callable(futures), total=total,
                                       desc="generate_cov_map"):
                        try:
                            if data.w is None:
                                data.w = future.result()
                            else:
                                data.w += future.result()
                        # for metadata errors
                        except Exception as e:
                            tb = ''.join(traceback.format_tb(e.__traceback__))
                            logger.error(f"Coverage map generation failed {time_str}: {tb} {e}")
                            continue
                        futures.remove(future)

                    if data.w is not None:
                        logger.info(f"Saving coverage map to {map_fits_file}")
                        enmap.write_map(map_fits_file, data.w)
                        f = enplot.plot(data.w, grid=True, downgrade=1, mask=0, ticks=10, colorbar=True)
                        logger.info(f"Saving coverage map png file to {map_png_file}")
                        enplot.write(map_png_file, f[0])
                else:
                    logger.info(f"Loading coverage map from {map_fits_file}")
                    data.w = enmap.read_map(map_fits_file)
                    if not os.path.exists(map_png_file):
                        logger.info(f"Saving coverage map png file to {map_png_file}")
                        f = enplot.plot(data.w, grid=True, downgrade=1, mask=0, ticks=10, colorbar=True)
                        enplot.write(map_png_file, f[0])

            if (not os.path.exists(report_file) or cfg.overwrite_html) and not cfg.skip_html:
                if data.cfg.longterm_obs_file != longterm_path:
                    longterm_data = ReportData.load(data.cfg.longterm_obs_file)
                    longterm_path = data.cfg.longterm_obs_file
                logger.info("Rendering report")
                render_report(
                    cfg,
                    data,
                    report_file,
                    template_dir=cfg.template_dir,
                    longterm_data=longterm_data,
                    map_png_file=map_png_file,
                )
                # update longterm obs file when running with monthly interval
                if longterm_path is not None and cfg.report_interval == "monthly":
                    logger.info("Appending interval to longterm report")
                    data.save(longterm_path, overwrite=False, update_footprints=False)
        except Exception as e:
            tb = ''.join(traceback.format_tb(e.__traceback__))
            logger.error(f"Failed to generate report for {time_str}: {tb} {e}")
            n_failed += 1

    create_manifest(cfg.output_root, os.path.join(cfg.output_root, "manifest.json"))

    env = Environment(loader=FileSystemLoader(cfg.template_dir))

    platforms = ["satp1", "satp2", "satp3", "lat"]

    if not cfg.skip_html or cfg.overwrite_html:
        template = env.get_template("platform_index.html")
        with open(os.path.join(cfg.output_root, "index.html"), "w", encoding="utf-8") as output_file:
            output_file.write(
                template.render(
                    platform=cfg.platform,
                    platforms=platforms,
                    reports=json.load(open(os.path.join(cfg.output_root, "manifest.json"))),
                )
            )
        if cfg.make_html_index:
            template = env.get_template("index.html")
            with open(os.path.join(os.path.dirname(os.path.dirname(cfg.output_root)), "index.html"), "w", encoding="utf-8") as output_file:
                output_file.write(template.render(platforms=platforms))

    if n_failed > 0:
        raise RuntimeError(f"{n_failed} reports failed to generate")


def render_report(
    cfg: GenerateReportConfig,
    data: ReportData,
    output_path: str,
    template_dir=None,
    longterm_data: Optional[ReportData] = None,
    map_png_file: Optional[str] = None,
):
    if template_dir is None:
        template_dir = os.path.join(os.path.dirname(__file__), "templates")

    env = Environment(loader=FileSystemLoader(template_dir))
    template = env.get_template("report.html")

    time_plots = {
        "el_vs_time": ("el_center", "Elevation [deg]", "Elevation", lambda x: np.round(x, 2)),
        "temp_vs_time": ("temp", "Ambient Temperature [°C]", "Ambient Temperature", lambda x: np.round(x, 2)),
        "uv_vs_time": ("uv", "UV Index", "UV Index", None),
        "wind_speed_vs_time": ("wind_speed", "Wind Speed [m/s]", "Wind Speed", None),
        "wind_dir_vs_time": ("wind_dir", "Wind Direction [deg]", "Wind Direction", None),
    }

    time_figs = {
        name: plots.plot_obs_timeseries(
            data,
            field=field,
            ylabel=ylabel,
            title=title,
            transform=transform,
        )
        for name, (field, ylabel, title, transform) in time_plots.items()
    }

    obs_efficiency_plots = plots.wafer_obs_efficiency(data, good_pwv_lim=cfg.good_pwv_lim)
    source_footprint_plots = plots.source_footprints(data)
    figures: Dict[str, go.Figure] = {
        "obs_efficiency_heatmap": obs_efficiency_plots.heatmap,
        "obs_efficiency_pie": obs_efficiency_plots.pie,
        "obs_efficiency_pie_pwv": obs_efficiency_plots.pie_good_pwv,
        "boresight_vs_time": plots.boresight_vs_time(data),
        "scan_type_vs_time": plots.scan_type_vs_time(data),
        "hwp_freq_vs_time": plots.hwp_freq_vs_time(data),
        "yield_vs_pwv": plots.yield_vs_pwv(data, longterm_data=longterm_data),
        "pwv_yield_vs_time": plots.pwv_and_yield_vs_time(data),
        "yield_hist": plots.yield_hist(data),
        "pwv_and_array_nep_vs_time": plots.pwv_and_nep_vs_time(data, field_name="array"),
        "array_nep_vs_pwv": plots.nep_vs_pwv(data, longterm_data=longterm_data, field_name="array"),
        "array_nep_hist": plots.nep_hist(data, field_name="array"),
        "pwv_and_det_nep_vs_time": plots.pwv_and_nep_vs_time(data, field_name="det"),
        "det_nep_vs_pwv": plots.nep_vs_pwv(data, longterm_data=longterm_data, field_name="det"),
        "det_nep_hist": plots.nep_hist(data, field_name="det"),
        "source_focalplane": source_footprint_plots.focalplane,
        "source_table": source_footprint_plots.table,
        "map_png": plots.cov_map_plot(map_png_file),
        **time_figs,
    }

    html_kw = dict(full_html=False, include_plotlyjs=False)
    if isinstance(data.cfg.start_time, str):
        start_time_str = data.cfg.start_time
    else:
        start_time_str = data.cfg.start_time.isoformat()
    if isinstance(data.cfg.stop_time, str):
        stop_time_str = data.cfg.stop_time
    else:
        stop_time_str = data.cfg.stop_time.isoformat()

    unique_obs = []
    # since lat obs_ids are per-tube (for stimulator too), keep only those whose start
    # times are further than some tolerance apart.
    if cfg.platform == "lat":
        start_times = []
        for o in data.obs_list:
            # keep only observations and not operations
            if o.obs_type != "obs":
                continue
            is_close = any(abs(o.start_time - start_time) <= 60 for start_time in start_times)
            if not is_close:
                unique_obs.append(o)
                start_times.append(o.start_time)
    else:
        unique_obs = [o for o in data.obs_list if o.obs_type == "obs"]

    start = dt.datetime.fromisoformat(start_time_str)
    stop = dt.datetime.fromisoformat(stop_time_str)

    total_time_hrs = (stop - start).total_seconds() / 3600
    # 10 minute time chunks
    NSEG = int(np.ceil(total_time_hrs * 6))

    if data.pwv is not None:

        t = np.asarray(data.pwv[0])
        pwv = np.asarray(data.pwv[1])

        t0 = start.timestamp()
        t1 = stop.timestamp()

        edges = np.linspace(t0, t1, NSEG + 1)

        good = 0
        valid = 0

        for i in range(NSEG):
            m = (t >= edges[i]) & (t < edges[i + 1])
            if not np.any(m):
                continue

            mean_pwv = np.nanmean(pwv[m])
            if not np.isfinite(mean_pwv):
                continue

            valid += 1

            if mean_pwv < cfg.good_pwv_lim:
                good += 1

        good_pwv_fraction_total = good / NSEG if NSEG > 0 else 0
        good_pwv_fraction_valid = good / valid if valid > 0 else np.nan

        good_pwv_time_hrs = total_time_hrs * good_pwv_fraction_total
        valid_pwv_time_hrs = total_time_hrs * (valid / NSEG) if NSEG > 0 else 0

    else:
        good = 0
        valid = 0
        good_pwv_fraction_total = 0
        good_pwv_fraction_valid = np.nan
        good_pwv_time_hrs = 0
        valid_pwv_time_hrs = 0

    cmb_good_pwv_time_hrs = np.sum(np.array([o.duration for o in unique_obs if o.obs_subtype == "cmb" and o.pwv < cfg.good_pwv_lim])) / 3600
    cmb_all_pwv_time_hrs = np.sum(np.array([o.duration for o in unique_obs if o.obs_subtype == "cmb" and np.isfinite(o.pwv)])) / 3600
    idle_good_pwv_time_hrs = good_pwv_time_hrs - cmb_good_pwv_time_hrs
    idle_valid_pwv_time_hrs = valid_pwv_time_hrs - cmb_all_pwv_time_hrs
    idle_all_pwv_time_hrs = total_time_hrs - cmb_all_pwv_time_hrs

    # get number of 20 min gaps (det setup time) and longest gap between obs_ids with obs type
    gaps = []
    longest_gap = 0
    unique_obs_sorted = sorted(unique_obs, key=lambda o: o.start_time)
    unique_obs_sorted = [o for o in unique_obs_sorted if o.obs_type == "obs"]
    for prev, curr in zip(unique_obs_sorted[:-1], unique_obs_sorted[1:]):
        gap = curr.start_time - prev.stop_time
        if gap > 1200:
            gaps.append(gap)
        if gap > longest_gap:
            longest_gap = gap

    jinja_data = {
        "data": data,
        "report_interval": cfg.report_interval.capitalize(),
        "plots": {
            k: v if isinstance(v, str) else v.to_html(**html_kw)
            for k, v in figures.items()
        },
        "general_stats": {
            "Platform": cfg.platform,
            "Start time": dt.datetime.fromisoformat(start_time_str).strftime("%A %m/%d/%Y  %H:%M (UTC)"),
            "Stop time": dt.datetime.fromisoformat(stop_time_str).strftime("%A %m/%d/%Y  %H:%M (UTC)"),
            "Number of Observations": len([o for o in unique_obs]),
            "Number of CMB Observations": len([o for o in unique_obs if o.obs_subtype == "cmb"]),
            "Number of Cal Observations": len([o for o in unique_obs if o.obs_subtype == "cal"]),
            "Number of > 20 min Gaps Between Obs": len(gaps),
            "Longest Gap Between Obs (hrs)": np.round(longest_gap / 3600, 2),
            "Time Spent on CMB Observations (hrs)": np.round(np.sum(np.array([o.duration for o in unique_obs if o.obs_subtype == "cmb"])) / 3600, 1),
            "Time Spent on Cal Observations (hrs)": np.round(np.sum(np.array([o.duration for o in unique_obs if o.obs_subtype == "cal"])) / 3600, 1),
            f"Percentage of Time on CMB Observations (Any slot | Good PWV < {cfg.good_pwv_lim}) [%]:": np.round(100 * cmb_good_pwv_time_hrs / good_pwv_time_hrs, 2) if good_pwv_time_hrs > 0 else np.nan,
            "Percentage of Time on CMB Observations (Any slot | Valid PWV) [%]:": np.round(100 * cmb_all_pwv_time_hrs / valid_pwv_time_hrs, 2) if valid_pwv_time_hrs > 0 else np.nan,
            "Percentage of Time on CMB Observations (Any slot) [%]:": np.round(100 * cmb_all_pwv_time_hrs / total_time_hrs, 2),
            f"Percentage of Time spent not observing CMB (Any slot | Good PWV < {cfg.good_pwv_lim}) [%]:": np.round(100 * idle_good_pwv_time_hrs / good_pwv_time_hrs, 2) if good_pwv_time_hrs > 0 else np.nan,
            "Percentage of Time spent not observing CMB (Any slot | Valid PWV) [%]:": np.round(100 * idle_valid_pwv_time_hrs / valid_pwv_time_hrs, 2) if valid_pwv_time_hrs > 0 else np.nan,
            "Percentage of Time spent not observing CMB (Any slot) [%]:": np.round(100 * idle_all_pwv_time_hrs / total_time_hrs, 2),
            "Average Duration of CMB Observations (hrs)": np.round(np.nanmean(v) / 3600, 2) if (v := [o.duration for o in unique_obs if o.obs_subtype == "cmb"]) else 0,
            "Average Duration of Cal Observations (hrs)": np.round(np.nanmean(v) / 3600, 2) if (v := [o.duration for o in unique_obs if o.obs_subtype == "cal"]) else 0,
            "Average Obs PWV (mm)": np.round(np.nanmean([o.pwv for o in unique_obs]), 3),
            "Median Obs PWV (mm)": np.round(np.nanmedian([o.pwv for o in unique_obs]), 3),
            "Stddev Obs PWV (mm)": np.round(np.nanstd([o.pwv for o in unique_obs]), 3),
            f"Good PWV Fraction of Total Time (PWV < {cfg.good_pwv_lim}) [%]": np.round(100 * good_pwv_fraction_total, 2),
            f"Good PWV Fraction of Valid PWV Time (PWV < {cfg.good_pwv_lim}) [%]": np.round(100 * good_pwv_fraction_valid, 2),
        }
    }

    calibration_days = {
        dt.datetime.fromtimestamp(
            o.start_time,
            tz=dt.timezone.utc,
        ).date()
        for o in unique_obs
        if o.obs_subtype == "cal"
    }

    jinja_data["general_stats"]["Days with Calibration Observations"] = len(
        calibration_days
    )

    if cfg.platform in ["satp1", "satp2", "satp3"]:
        jinja_data["general_stats"]["Time Spent on Wiregrid Measurements (hrs)"] = np.round(
            np.sum(
                np.array([
                    o.duration
                    for o in unique_obs
                    if "wiregrid" in o.obs_tags
                ])
            ) / 3600,
            1,
        )

        report_days = set()
        day = start.replace(
            hour=0,
            minute=0,
            second=0,
            microsecond=0,
        )

        while day < stop:
            report_days.add(day.date())
            day += dt.timedelta(days=1)

        wiregrid_days = {
            dt.datetime.fromtimestamp(
                o.start_time,
                tz=dt.timezone.utc,
            ).date()
            for o in unique_obs
            if "wiregrid" in o.obs_tags
        }

        jinja_data["general_stats"]["Days without Wiregrid Measurement"] = len(
            report_days - wiregrid_days
        )

    elif cfg.platform == "lat":
        jinja_data["general_stats"]["Time Spent on Stimulator Measurements (hrs)"] = np.round(np.sum(np.array([o.duration for o in unique_obs if "stimulator" in o.obs_tags])) / 3600, 1)

    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write(template.render(jinja_data))


def get_parser(
    parser: Optional[argparse.ArgumentParser] = None,
) -> argparse.ArgumentParser:
    if parser is None:
        p = argparse.ArgumentParser()
    else:
        p = parser
    p.add_argument(
        "cfg", type=str, help="yaml configuration file."
    )
    return p


def main(
    cfg: str,
    start_time: Optional[Union[dt.datetime, int, float, str]] = None,
    stop_time: Optional[Union[dt.datetime, int, float, str]] = None,
    report_interval: Optional[str] = None,
    overwrite_html: Optional[bool] = None,
    overwrite_data: Optional[bool] = None,
    overwrite_cov_map: Optional[bool] = None,
    load_source_footprints: Optional[bool] = None,
    make_cov_map: Optional[bool] = None,
    map_res_arcmin: Optional[float] = None,
    nproc: int = 1
) -> None:

    rank, executor, as_completed_callable = get_exec_env(nproc)

    if rank == 0:
        _main(
            cfg=cfg,
            executor=executor,
            as_completed_callable=as_completed_callable,
            start_time=start_time,
            stop_time=stop_time,
            report_interval=report_interval,
            overwrite_html=overwrite_html,
            overwrite_data=overwrite_data,
            overwrite_cov_map=overwrite_cov_map,
            load_source_footprints=load_source_footprints,
            make_cov_map=make_cov_map,
            map_res_arcmin=map_res_arcmin,
        )

if __name__ == '__main__':
    main_launcher(main, get_parser)
