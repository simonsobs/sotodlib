import argparse
import datetime as dt
import json
import os
import re
import traceback
from importlib import reload
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import plotly.graph_objects as go
import yaml
from dateutil.relativedelta import relativedelta
from jinja2 import Environment, FileSystemLoader
from pixell import enmap, enplot
from tqdm.auto import tqdm

from sotodlib import coords
from sotodlib.core import Context
from sotodlib.mapmaking.utils import downsample_obs
from sotodlib.qa.quality_reports import plots
from sotodlib.qa.quality_reports.report_data import (
    ReportData,
    ReportDataConfig,
    get_and_merge_apex_pwv,
    load_hkdb,
)
from sotodlib.site_pipeline.utils.logging import init_logger
from sotodlib.site_pipeline.utils.pipeline import main_launcher
from sotodlib.utils.procs_pool import get_exec_env

reload(plots)

SAT_PLATFORMS = ("satp1", "satp2", "satp3")
PLATFORMS = (*SAT_PLATFORMS, "lat")
REPORT_INTERVALS = ("range", "daily", "weekly", "monthly")
MANIFEST_CADENCES = ("weekly", "monthly")
TOCO_PWV_KEY = "env-radiometer-class.pwvs.pwv"

SECONDS_PER_HOUR = 3600
PWV_SEGMENT_SECONDS = 600
GAP_THRESHOLD_SECONDS = 20 * 60
LAT_OBS_TOLERANCE_SECONDS = 60
REPORT_BUFFER = dt.timedelta(hours=1)

COVERAGE_PLOT_KW = dict(grid=True, downgrade=1, mask=0, ticks=10, colorbar=True)

TIME_PLOTS = {
    "el_vs_time": ("el_center", "Elevation [deg]", "Elevation", lambda x: np.round(x, 2)),
    "temp_vs_time": ("temp", "Ambient Temperature [°C]", "Ambient Temperature", lambda x: np.round(x, 2)),
    "uv_vs_time": ("uv", "UV Index", "UV Index", None),
    "wind_speed_vs_time": ("wind_speed", "Wind Speed [m/s]", "Wind Speed", None),
    "wind_dir_vs_time": ("wind_dir", "Wind Direction [deg]", "Wind Direction", None),
}

logger = init_logger("generate_reports", "generate-reports: ")


def _to_utc_datetime(time: Union[dt.datetime, int, float, str, None]) -> dt.datetime:
    if time is None:
        return dt.datetime.now(tz=dt.timezone.utc)
    if isinstance(time, (int, float)):
        return dt.datetime.fromtimestamp(time, tz=dt.timezone.utc)
    if isinstance(time, str):
        time = dt.datetime.fromisoformat(time)
    if isinstance(time, dt.datetime):
        if time.tzinfo is None:
            return time.replace(tzinfo=dt.timezone.utc)
        return time.astimezone(dt.timezone.utc)
    raise TypeError(f"Could not convert type {type(time)} to datetime")


def _traceback(exc: Exception) -> str:
    return "".join(traceback.format_tb(exc.__traceback__))


def _duration_hours(obs_list) -> float:
    return np.sum([o.duration for o in obs_list]) / SECONDS_PER_HOUR


def _average_duration_hours(obs_list) -> float:
    if not obs_list:
        return 0
    return np.nanmean([o.duration for o in obs_list]) / SECONDS_PER_HOUR


def _safe_percent(value: float, total: float) -> float:
    return np.round(100 * value / total, 2) if total > 0 else np.nan


def _has_finite_data(value) -> bool:
    arr = np.asarray(value)
    if arr.size == 0:
        return False
    if arr.dtype.names is not None:
        return any(_has_finite_data(arr[name]) for name in arr.dtype.names)
    try:
        return bool(np.any(np.isfinite(arr.astype(float))))
    except (TypeError, ValueError):
        return False


def _apex_status_msg(status: Optional[bool]) -> str:
    if status is True:
        text = "APEX PWV data: successfully read"
        background = "#e8f5e9"
        border = "#2e7d32"
        color = "#1b5e20"
    elif status is False:
        text = "APEX PWV data: not loaded"
        background = "#ffebee"
        border = "#c62828"
        color = "#b71c1c"
    else:
        text = "APEX PWV data: status unavailable"
        background = "#fff8e1"
        border = "#f9a825"
        color = "#795548"

    return (
        f'<div style="margin:12px 20px; padding:10px 14px; border-left:5px solid {border}; '
        f'background:{background}; color:{color}; font-weight:600; border-radius:4px;">{text}</div>'
    )


def _inject_html_msg(html: str, msg: str) -> str:
    match = re.search(r"<body\b[^>]*>", html, flags=re.IGNORECASE)
    if match is None:
        return msg + html
    return html[:match.end()] + msg + html[match.end():]


def _obs_dates(obs_list) -> set:
    return {
        dt.datetime.fromtimestamp(o.start_time, tz=dt.timezone.utc).date()
        for o in obs_list
    }


def _report_days(start: dt.datetime, stop: dt.datetime) -> set:
    days = set()
    day = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while day < stop:
        days.add(day.date())
        day += dt.timedelta(days=1)
    return days


def _save_coverage_png(w, map_png_file: str) -> None:
    logger.info(f"Saving coverage map png file to {map_png_file}")
    plot = enplot.plot(w, **COVERAGE_PLOT_KW)
    enplot.write(map_png_file, plot[0])


def _get_unique_observations(data: ReportData, platform: str):
    obs = [o for o in data.obs_list if o.obs_type == "obs"]
    if platform != "lat":
        return obs

    unique_obs = []
    start_times = []
    for o in obs:
        if any(abs(o.start_time - start_time) <= LAT_OBS_TOLERANCE_SECONDS for start_time in start_times):
            continue
        unique_obs.append(o)
        start_times.append(o.start_time)
    return unique_obs


def _pwv_time_stats(pwv_data, start: dt.datetime, stop: dt.datetime, good_pwv_lim: float):
    total_time_hrs = (stop - start).total_seconds() / SECONDS_PER_HOUR
    nseg = int(np.ceil((stop - start).total_seconds() / PWV_SEGMENT_SECONDS))

    if pwv_data is None or nseg <= 0:
        return {
            "total_time_hrs": total_time_hrs,
            "good_fraction_total": 0,
            "good_fraction_valid": np.nan,
            "good_time_hrs": 0,
            "valid_time_hrs": 0,
        }

    times = np.asarray(pwv_data[0])
    pwv = np.asarray(pwv_data[1])
    edges = np.linspace(start.timestamp(), stop.timestamp(), nseg + 1)

    good = 0
    valid = 0
    for i in range(nseg):
        mask = (times >= edges[i]) & (times < edges[i + 1])
        if not np.any(mask):
            continue

        mean_pwv = np.nanmean(pwv[mask])
        if not np.isfinite(mean_pwv):
            continue

        valid += 1
        if mean_pwv < good_pwv_lim:
            good += 1

    good_fraction_total = good / nseg
    good_fraction_valid = good / valid if valid > 0 else np.nan

    return {
        "total_time_hrs": total_time_hrs,
        "good_fraction_total": good_fraction_total,
        "good_fraction_valid": good_fraction_valid,
        "good_time_hrs": total_time_hrs * good_fraction_total,
        "valid_time_hrs": total_time_hrs * valid / nseg,
    }


def generate_coverage_map(ctx_path: str, obs_id: str, map_res_arcmin: float = 10.0):
    """Load an obs_id and generate a hits map with pixell."""
    ctx = Context(ctx_path)
    res = map_res_arcmin / 60.0 * coords.DEG
    geom = enmap.fullsky_geometry(res=res, proj="car")

    aman = ctx.get_obs(obs_id, no_signal=True)
    aman.restrict("dets", np.isfinite(aman.focal_plane.gamma))
    aman = downsample_obs(aman, 100, skip_signal=True)
    aman.restrict("dets", aman.dets.vals[::10])

    p = coords.P.for_tod(aman, geom=geom, comps="T")
    return p.to_weights(aman)


def parse_range(folder_name):
    try:
        start, end = folder_name.split("_")
        return dt.datetime.strptime(start, "%Y%m%d"), dt.datetime.strptime(end, "%Y%m%d")
    except Exception:
        return None, None


def create_manifest(base_dir: str, output_file: str):
    manifest = []

    for cadence in MANIFEST_CADENCES:
        parent = os.path.join(base_dir, cadence)
        if not os.path.isdir(parent):
            continue

        entries = []
        candidates = []

        for folder_name in sorted(os.listdir(parent), reverse=True):
            folder_path = os.path.join(parent, folder_name)
            report_path = os.path.join(folder_path, "report.html")

            if not os.path.isdir(folder_path) or not os.path.isfile(report_path):
                continue

            rel_path = os.path.relpath(report_path, start=base_dir).replace(os.sep, "/")
            entries.append({"label": f"{cadence} / {folder_name}", "rel_path": rel_path})

            start, end = parse_range(folder_name)
            if end is not None:
                candidates.append((end, start, rel_path))

        if candidates:
            _, _, latest_path = max(candidates)
            entries.insert(0, {"label": f"{cadence} / latest", "rel_path": latest_path})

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
        self.platform = platform
        self.site_url = site_url
        self.report_interval = report_interval
        self.start_time = _to_utc_datetime(start_time)
        self.stop_time = _to_utc_datetime(stop_time)
        self.output_root = output_root
        self.data_config = data_config
        self.overwrite_html = overwrite_html
        self.overwrite_data = overwrite_data
        self.overwrite_cov_map = overwrite_cov_map
        self.skip_html = skip_html
        self.template_dir = template_dir
        self.make_html_index = make_html_index
        self.good_pwv_lim = good_pwv_lim
        self.map_res_arcmin = map_res_arcmin
        self.time_intervals = self._build_time_intervals()

    def _build_time_intervals(self) -> List[Tuple[dt.datetime, dt.datetime]]:
        if self.report_interval == "range":
            return [(self.start_time, self.stop_time)]

        if self.report_interval == "daily":
            delta = dt.timedelta(days=1)
        elif self.report_interval == "weekly":
            delta = dt.timedelta(weeks=1)
        elif self.report_interval == "monthly":
            delta = relativedelta(months=1)
        else:
            raise ValueError(f"Invalid report_interval: {self.report_interval}")

        intervals = []
        start = self.start_time
        latest_stop = dt.datetime.now(tz=dt.timezone.utc) - REPORT_BUFFER

        while start < self.stop_time:
            stop = start + delta
            if stop > latest_stop:
                break
            intervals.append((start, stop))
            start += delta

        return intervals

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GenerateReportConfig":
        return cls(**data)

    @classmethod
    def from_yaml(cls, path: str) -> "GenerateReportConfig":
        with open(path, "r") as f:
            return cls(**yaml.safe_load(f))


def _apply_cli_overrides(
    cfg: Dict[str, Any],
    start_time=None,
    stop_time=None,
    report_interval=None,
    overwrite_html=None,
    overwrite_data=None,
    overwrite_cov_map=None,
    load_source_footprints=None,
    make_cov_map=None,
    map_res_arcmin=None,
) -> None:
    direct_overrides = {
        "start_time": start_time,
        "stop_time": stop_time,
        "overwrite_html": overwrite_html,
        "overwrite_data": overwrite_data,
        "overwrite_cov_map": overwrite_cov_map,
        "map_res_arcmin": map_res_arcmin,
    }

    for key, value in direct_overrides.items():
        if value is not None:
            cfg[key] = value

    if report_interval is not None and report_interval in REPORT_INTERVALS:
        cfg["report_interval"] = report_interval

    data_overrides = {
        "load_source_footprints": load_source_footprints,
        "make_cov_map": make_cov_map,
    }
    for key, value in data_overrides.items():
        if value is not None:
            cfg["data_config"][key] = value


def _load_current_pwv(data_cfg: ReportDataConfig):
    try:
        hkdb_data = load_hkdb(data_cfg)
    except Exception:
        hkdb_data = None

    toco_pwv = hkdb_data.get(TOCO_PWV_KEY) if hkdb_data is not None else None
    return get_and_merge_apex_pwv(data_cfg, toco_pwv)


def _build_figures(
    cfg: GenerateReportConfig,
    data: ReportData,
    longterm_data: Optional[ReportData],
    map_png_file: Optional[str],
) -> Dict[str, Union[go.Figure, str]]:
    time_figs = {
        name: plots.plot_obs_timeseries(
            data,
            field=field,
            ylabel=ylabel,
            title=title,
            transform=transform,
        )
        for name, (field, ylabel, title, transform) in TIME_PLOTS.items()
    }

    obs_efficiency = plots.wafer_obs_efficiency(data, good_pwv_lim=cfg.good_pwv_lim)
    source_footprints = plots.source_footprints(data)

    figures = {
        "obs_efficiency_heatmap": obs_efficiency.heatmap,
        "obs_efficiency_pie": obs_efficiency.pie,
        "obs_efficiency_pie_pwv": obs_efficiency.pie_good_pwv,
        "boresight_vs_time": plots.boresight_vs_time(data),
        "scan_type_vs_time": plots.scan_type_vs_time(data),
        "hwp_freq_vs_time": plots.hwp_freq_vs_time(data),
        "yield_vs_pwv": plots.yield_vs_pwv(data, longterm_data=longterm_data),
        "pwv_yield_vs_time": plots.pwv_and_yield_vs_time(data),
        "yield_hist": plots.yield_hist(data),
        "source_focalplane": source_footprints.focalplane,
        "source_table": source_footprints.table,
        "map_png": plots.cov_map_plot(map_png_file),
        **time_figs,
    }

    for field_name in ("array", "det"):
        figures[f"pwv_and_{field_name}_nep_vs_time"] = plots.pwv_and_nep_vs_time(
            data, field_name=field_name
        )
        figures[f"{field_name}_nep_vs_pwv"] = plots.nep_vs_pwv(
            data, longterm_data=longterm_data, field_name=field_name
        )
        figures[f"{field_name}_nep_hist"] = plots.nep_hist(data, field_name=field_name)

    return figures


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
        cfg_dict = yaml.safe_load(f)

    _apply_cli_overrides(
        cfg_dict,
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
    cfg = GenerateReportConfig.from_dict(cfg_dict)

    base_path = os.path.join(cfg.output_root, cfg.report_interval)
    manifest_file = os.path.join(cfg.output_root, "manifest.json")
    n_failed = 0

    for start_time, stop_time in tqdm(cfg.time_intervals, total=len(cfg.time_intervals), desc="Running Interval"):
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
        os.makedirs(subdir, exist_ok=True)

        try:
            if not os.path.exists(data_file) or cfg.overwrite_data:
                data: ReportData = ReportData.build(data_cfg)
                data.save(data_file)
            else:
                data = ReportData.load(data_file)
                data.pwv = _load_current_pwv(data_cfg)
                data.cfg.apex_data_success = data_cfg.apex_data_success

            if data_cfg.make_cov_map:
                if not os.path.exists(map_fits_file) or cfg.overwrite_cov_map:
                    logger.info("Generating new coverage map")
                    cmb_obs = [o for o in data.obs_list if o.obs_subtype == "cmb"]
                    futures = [
                        executor.submit(generate_coverage_map, data.cfg.ctx_path, o.obs_id, cfg.map_res_arcmin)
                        for o in cmb_obs
                    ]

                    for future in tqdm(
                        as_completed_callable(futures),
                        total=len(futures),
                        desc="generate_cov_map",
                    ):
                        try:
                            w = future.result()
                            data.w = w if data.w is None else data.w + w
                        except Exception as exc:
                            logger.error(
                                f"Coverage map generation failed {time_str}: "
                                f"{_traceback(exc)} {exc}"
                            )

                    if data.w is not None:
                        logger.info(f"Saving coverage map to {map_fits_file}")
                        enmap.write_map(map_fits_file, data.w)
                        _save_coverage_png(data.w, map_png_file)
                else:
                    logger.info(f"Loading coverage map from {map_fits_file}")
                    data.w = enmap.read_map(map_fits_file)
                    if not os.path.exists(map_png_file):
                        _save_coverage_png(data.w, map_png_file)

            should_render = (not os.path.exists(report_file) or cfg.overwrite_html) and not cfg.skip_html
            if should_render:
                longterm_path = data.cfg.longterm_obs_file
                if longterm_path is not None:
                    longterm_data = ReportData.load(longterm_path)

                logger.info("Rendering report")
                render_report(
                    cfg,
                    data,
                    report_file,
                    template_dir=cfg.template_dir,
                    longterm_data=longterm_data,
                    map_png_file=map_png_file,
                )

                if longterm_path is not None and cfg.report_interval == "monthly":
                    logger.info("Appending interval to longterm report")
                    data.save(longterm_path, overwrite=False, update_footprints=False)

        except Exception as exc:
            logger.error(f"Failed to generate report for {time_str}: {_traceback(exc)} {exc}")
            n_failed += 1

    create_manifest(cfg.output_root, manifest_file)

    if not cfg.skip_html or cfg.overwrite_html:
        env = Environment(loader=FileSystemLoader(cfg.template_dir))

        with open(manifest_file, "r", encoding="utf-8") as f:
            reports = json.load(f)

        template = env.get_template("platform_index.html")
        platform_index = os.path.join(cfg.output_root, "index.html")
        with open(platform_index, "w", encoding="utf-8") as output_file:
            output_file.write(template.render(platform=cfg.platform, platforms=PLATFORMS, reports=reports))

        if cfg.make_html_index:
            template = env.get_template("index.html")
            root_index = os.path.join(os.path.dirname(os.path.dirname(cfg.output_root)), "index.html")
            with open(root_index, "w", encoding="utf-8") as output_file:
                output_file.write(template.render(platforms=PLATFORMS))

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
    figures = _build_figures(cfg, data, longterm_data, map_png_file)

    html_kw = dict(full_html=False, include_plotlyjs=False)
    plot_html = {
        name: figure if isinstance(figure, str) else figure.to_html(**html_kw)
        for name, figure in figures.items()
    }

    start = _to_utc_datetime(data.cfg.start_time)
    stop = _to_utc_datetime(data.cfg.stop_time)
    unique_obs = _get_unique_observations(data, cfg.platform)
    cmb_obs = [o for o in unique_obs if o.obs_subtype == "cmb"]
    cal_obs = [o for o in unique_obs if o.obs_subtype == "cal"]

    cmb_obs_ids = {o.obs_id: o for o in data.obs_list if o.obs_type == "obs" and o.obs_subtype == "cmb"}
    yield_obs_ids = {obs_id for obs_id, o in cmb_obs_ids.items() if _has_finite_data(o.num_valid_dets)}
    noise_obs_ids = {
        obs_id
        for obs_id, o in cmb_obs_ids.items()
        if _has_finite_data(o.array_nep) or _has_finite_data(o.det_nep)
    }
    yield_noise_obs_ids = yield_obs_ids & noise_obs_ids
    n_cmb_obs_ids = len(cmb_obs_ids)

    pwv_stats = _pwv_time_stats(data.pwv, start, stop, cfg.good_pwv_lim)
    total_time_hrs = pwv_stats["total_time_hrs"]
    good_pwv_time_hrs = pwv_stats["good_time_hrs"]
    valid_pwv_time_hrs = pwv_stats["valid_time_hrs"]

    cmb_good_pwv_obs = [o for o in cmb_obs if o.pwv < cfg.good_pwv_lim]
    cmb_valid_pwv_obs = [o for o in cmb_obs if np.isfinite(o.pwv)]

    cmb_time_hrs = _duration_hours(cmb_obs)
    cal_time_hrs = _duration_hours(cal_obs)
    cmb_good_pwv_time_hrs = _duration_hours(cmb_good_pwv_obs)
    cmb_valid_pwv_time_hrs = _duration_hours(cmb_valid_pwv_obs)

    idle_good_pwv_time_hrs = good_pwv_time_hrs - cmb_good_pwv_time_hrs
    idle_valid_pwv_time_hrs = valid_pwv_time_hrs - cmb_valid_pwv_time_hrs
    idle_all_pwv_time_hrs = total_time_hrs - cmb_valid_pwv_time_hrs

    sorted_obs = sorted(unique_obs, key=lambda o: o.start_time)
    gap_values = [
        curr.start_time - prev.stop_time
        for prev, curr in zip(sorted_obs[:-1], sorted_obs[1:])
    ]
    gaps = [gap for gap in gap_values if gap > GAP_THRESHOLD_SECONDS]
    longest_gap = max(gap_values, default=0)

    obs_pwv = [o.pwv for o in unique_obs]
    general_stats = {
        "Platform": cfg.platform,
        "Start time": start.strftime("%A %m/%d/%Y  %H:%M (UTC)"),
        "Stop time": stop.strftime("%A %m/%d/%Y  %H:%M (UTC)"),
        "Number of Observations": len(unique_obs),
        "Number of CMB Observations": len(cmb_obs),
        "Number of Cal Observations": len(cal_obs),
        "Number of CMB obs_ids": n_cmb_obs_ids,
        "Number of CMB obs_ids with Yield Data": len(yield_obs_ids),
        "Percentage of CMB obs_ids with Yield Data [%]": _safe_percent(len(yield_obs_ids), n_cmb_obs_ids),
        "Number of CMB obs_ids with Noise Data": len(noise_obs_ids),
        "Percentage of CMB obs_ids with Noise Data [%]": _safe_percent(len(noise_obs_ids), n_cmb_obs_ids),
        "Number of CMB obs_ids with Yield and Noise Data": len(yield_noise_obs_ids),
        "Percentage of CMB obs_ids with Yield and Noise Data [%]": _safe_percent(len(yield_noise_obs_ids), n_cmb_obs_ids),
        "Number of > 20 min Gaps Between Obs": len(gaps),
        "Longest Gap Between Obs (hrs)": np.round(longest_gap / SECONDS_PER_HOUR, 2),
        "Time Spent on CMB Observations (hrs)": np.round(cmb_time_hrs, 1),
        "Time Spent on Cal Observations (hrs)": np.round(cal_time_hrs, 1),
        f"Percentage of Time on CMB Observations (Any slot | Good PWV < {cfg.good_pwv_lim}) [%]:": _safe_percent(
            cmb_good_pwv_time_hrs, good_pwv_time_hrs
        ),
        "Percentage of Time on CMB Observations (Any slot | Valid PWV) [%]:": _safe_percent(
            cmb_valid_pwv_time_hrs, valid_pwv_time_hrs
        ),
        "Percentage of Time on CMB Observations (Any slot) [%]:": _safe_percent(
            cmb_valid_pwv_time_hrs, total_time_hrs
        ),
        f"Percentage of Time spent not observing CMB (Any slot | Good PWV < {cfg.good_pwv_lim}) [%]:": _safe_percent(
            idle_good_pwv_time_hrs, good_pwv_time_hrs
        ),
        "Percentage of Time spent not observing CMB (Any slot | Valid PWV) [%]:": _safe_percent(
            idle_valid_pwv_time_hrs, valid_pwv_time_hrs
        ),
        "Percentage of Time spent not observing CMB (Any slot) [%]:": _safe_percent(
            idle_all_pwv_time_hrs, total_time_hrs
        ),
        "Average Duration of CMB Observations (hrs)": np.round(_average_duration_hours(cmb_obs), 2),
        "Average Duration of Cal Observations (hrs)": np.round(_average_duration_hours(cal_obs), 2),
        "Average Obs PWV (mm)": np.round(np.nanmean(obs_pwv), 3),
        "Median Obs PWV (mm)": np.round(np.nanmedian(obs_pwv), 3),
        "Stddev Obs PWV (mm)": np.round(np.nanstd(obs_pwv), 3),
        f"Good PWV Fraction of Total Time (PWV < {cfg.good_pwv_lim}) [%]": np.round(
            100 * pwv_stats["good_fraction_total"], 2
        ),
        f"Good PWV Fraction of Valid PWV Time (PWV < {cfg.good_pwv_lim}) [%]": np.round(
            100 * pwv_stats["good_fraction_valid"], 2
        ),
        "Days with Calibration Observations": len(_obs_dates(cal_obs)),
    }

    if cfg.platform in SAT_PLATFORMS:
        wiregrid_obs = [o for o in unique_obs if "wiregrid" in o.obs_tags]
        general_stats["Time Spent on Wiregrid Measurements (hrs)"] = np.round(
            _duration_hours(wiregrid_obs), 1
        )
        general_stats["Days without Wiregrid Measurement"] = len(
            _report_days(start, stop) - _obs_dates(wiregrid_obs)
        )
    elif cfg.platform == "lat":
        stimulator_obs = [o for o in unique_obs if "stimulator" in o.obs_tags]
        general_stats["Time Spent on Stimulator Measurements (hrs)"] = np.round(
            _duration_hours(stimulator_obs), 1
        )

    jinja_data = {
        "data": data,
        "report_interval": cfg.report_interval.capitalize(),
        "cmb_plot_views": plots.get_cmb_plot_views(data),
        "plots": plot_html,
        "general_stats": general_stats,
        "apex_data_success": data.cfg.apex_data_success,
    }

    html = template.render(jinja_data)
    html = _inject_html_msg(html, _apex_status_msg(data.cfg.apex_data_success))

    with open(output_path, "w", encoding="utf-8") as output_file:
        output_file.write(html)


def get_parser(parser: Optional[argparse.ArgumentParser] = None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser() if parser is None else parser
    p.add_argument("cfg", type=str, help="yaml configuration file.")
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
    nproc: int = 1,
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


if __name__ == "__main__":
    main_launcher(main, get_parser)
