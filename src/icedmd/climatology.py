"""
Backward-looking climatologies of sea ice concentration, used as forecast baselines.

Both baselines use only data up to the fit end, never the forecast years:

- all prior years: the climatology of the whole record up to the fit end;
- 10-yr look-back + linear trend: the climatology of the last 10 years before the
  fit end, plus a linear trend of the climatological anomaly fitted per cell and
  position in the annual cycle over the same years and extrapolated to each target.

The hindcast builds them from the 15-day snapshots (`*_snapshots`), with the same
snapshots the fit uses (stamped on or before the fit end). The 15-day windows run on
from the record start and drift through the calendar, so each target snapshot gets,
from every earlier year, the snapshots linearly interpolated to its position in the
annual cycle (the centre of its window, on a 365-day calendar).

The full-resolution example (scripts/build_example_data.py) builds them from daily
data (`*_series`), cut at the fit end day and averaged over the same 15 days as each
snapshot. Daily climatologies use a 365-day calendar (29 February dropped), laid out
on the real calendar of the target days (29 February filled between 28 February and
1 March).

- `all_prior_years_snapshots`, `lookback_trend_snapshots`: from 15-day snapshots
- `all_prior_years_series`, `lookback_trend_series`: daily series from daily data
- `target_days`, `on_snapshots`: daily target days and their snapshot averages
- `write_cache`, `read_cache`: store climatologies with the inputs that made them

Testing the 15-day snapshot versions against the daily ones over the 125 hindcast
fit ends changed the first-year regime errors by at most 0.009 x 10^6 km^2 (|SIA
error|) and 0.07 percentage points (MAE), far less than the gaps between methods.
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

# Fewer days than this before the fit end give no climatology
MIN_DAYS = 4 * 365


def noleap_years(times):
    """Times as years on a 365-day calendar: year + (day of year - 1) / 365.

    29 February lies halfway between 28 February and 1 March. The time of day counts
    as a fraction of a day.

    :param times: Time stamps (numpy datetime64 or DatetimeIndex).
    :return: float array of years.
    """
    times = pd.DatetimeIndex(times)
    day_fraction = np.asarray((times - times.normalize()) / pd.Timedelta(days=1))
    doy = times.dayofyear.values.astype(float)
    after_feb = times.is_leap_year & (doy >= 60)
    doy = np.where(after_feb & (doy == 60), 59.5, doy)
    doy = np.where(after_feb & (doy > 60), doy - 1, doy)
    return times.year.values + (doy - 1 + day_fraction) / 365


def window_centres(snapshot_times, record_end, window_days=15):
    """Centres of the snapshot windows, as years on a 365-day calendar.

    :param snapshot_times: Snapshot time stamps (first day of each window).
    :param record_end: Last day of the record; cuts the last window.
    :param window_days: Length of each snapshot window (days).
    :return: float array of years (`noleap_years`).
    """
    stamps = pd.DatetimeIndex(snapshot_times)
    record_end = pd.Timestamp(record_end)
    last_days = stamps + pd.Timedelta(days=window_days - 1)
    last_days = last_days.where(last_days <= record_end, record_end)
    return noleap_years(stamps + (last_days - stamps) / 2)


def at_annual_phase(t_used, values_used, t_target):
    """The used snapshots interpolated to each target's phase in every year.

    For a target at time t with phase p = t - floor(t), each year y gives the
    snapshots linearly interpolated in time to y + p (across the turn of the year
    where needed). Years where y + p lies outside the used snapshots give NaN.

    :param t_used: Window centres of the used snapshots (years, increasing).
    :param values_used: Used snapshots, (n_used, n_cells).
    :param t_target: Window centres of the target snapshots (years).
    :return: (values, t): values (n_years, n_targets, n_cells) and their times
        (n_years, n_targets), NaN where outside the used snapshots.
    """
    phase = t_target - np.floor(t_target)
    years = np.arange(np.floor(t_used[0]) - 1, np.floor(t_used[-1]) + 1)
    t = years[:, None] + phase[None, :]
    inside = (t >= t_used[0]) & (t <= t_used[-1])
    t_clipped = np.clip(t, t_used[0], t_used[-1])
    upper = np.clip(np.searchsorted(t_used, t_clipped), 1, t_used.size - 1)
    lower = upper - 1
    weight = (t_clipped - t_used[lower]) / (t_used[upper] - t_used[lower])
    values = (1 - weight[..., None]) * values_used[lower]
    values += weight[..., None] * values_used[upper]
    values[~inside] = np.nan
    t[~inside] = np.nan
    return values, t


def all_prior_years_snapshots(
    snapshots, snapshot_times, record_end, fit_end, target_times, min_days=MIN_DAYS
):
    """All-prior-years climatology from the 15-day snapshots.

    Uses the snapshots stamped on or before `fit_end`, so it ends with the last
    snapshot of the fit.

    :param snapshots: All snapshots on the masked cells, (n_time, n_cells).
    :param snapshot_times: Their time stamps (first day of each window).
    :param record_end: Last day of the record (end of the last window).
    :param fit_end: Last snapshot stamp that may be used (inclusive).
    :param target_times: Stamps of the target (fit and forecast) snapshots.
    :param min_days: Fewer days (15 per used snapshot) give None.
    :return: Climatology, (n_targets, n_cells), or None.
    """
    times = pd.DatetimeIndex(snapshot_times)
    used = times <= pd.Timestamp(fit_end)
    if 15 * used.sum() < min_days:
        return None
    values, _ = at_annual_phase(
        window_centres(times[used], record_end),
        snapshots[used],
        window_centres(target_times, record_end),
    )
    return np.nanmean(values, axis=0)


def lookback_trend_snapshots(
    snapshots,
    snapshot_times,
    record_end,
    fit_end,
    target_times,
    years=10,
    min_days=MIN_DAYS,
):
    """10-yr look-back + linear trend climatology from the 15-day snapshots.

    Uses the snapshots stamped in the `years` x 365 days up to `fit_end`. The trend
    is the least-squares slope against time of the look-back values at each
    target's phase, per cell; each line passes through their mean. Climatology plus
    trend is clipped to [0, 1].

    :param snapshots: All snapshots on the masked cells, (n_time, n_cells).
    :param snapshot_times: Their time stamps (first day of each window).
    :param record_end: Last day of the record (end of the last window).
    :param fit_end: Last snapshot stamp that may be used (inclusive).
    :param target_times: Stamps of the target (fit and forecast) snapshots.
    :param years: Length of the look-back window (years of 365 days).
    :param min_days: Fewer look-back days (15 per used snapshot) give None.
    :return: Climatology, (n_targets, n_cells), or None.
    """
    times = pd.DatetimeIndex(snapshot_times)
    fit_end = pd.Timestamp(fit_end)
    lookback_start = fit_end - pd.Timedelta(days=365 * years)
    used = (times <= fit_end) & (times > lookback_start)
    if 15 * used.sum() < min_days:
        return None
    t_target = window_centres(target_times, record_end)
    t_used = window_centres(times[used], record_end)
    values, t = at_annual_phase(t_used, snapshots[used], t_target)

    # Mean and least-squares slope (1/yr) per target and cell
    mean = np.nanmean(values, axis=0)
    mean_t = np.nanmean(t, axis=0)
    dt = t - mean_t
    slope = np.nansum((values - mean) * dt[..., None], axis=0)
    slope /= np.nansum(dt**2, axis=0)[:, None]
    return np.clip(mean + slope * (t_target - mean_t)[:, None], 0.0, 1.0)


def target_days(daily_time, snapshot_times, window_days=15):
    """The daily time stamps covered by the snapshots, plus one margin day each side.

    The margin days let a 29 February at the edge of a snapshot be interpolated.
    Days past the end of the record are not included, so the last snapshot of the
    record covers only the days that exist, as in the observations.

    :param daily_time: The `time` coordinate of the daily data (real calendar).
    :param snapshot_times: Consecutive snapshot time stamps, `window_days` apart.
    :param window_days: Length of each snapshot window (days).
    :return: The selected `time` coordinate.
    """
    first_day = pd.Timestamp(snapshot_times[0]) - pd.Timedelta(days=1)
    last_day = pd.Timestamp(snapshot_times[-1]) + pd.Timedelta(days=window_days)
    return daily_time.sel(time=slice(first_day, last_day))


def all_prior_years_series(daily, fit_end, days, min_days=MIN_DAYS):
    """All-prior-years climatology as a daily series on `days`.

    :param daily: Daily concentration, dims (time, x, y).
    :param fit_end: Last day that may be used (inclusive).
    :param days: Target days (real calendar), e.g. from `target_days`.
    :param min_days: Fewer days from the record start to `fit_end` give None.
    :return: Climatology with dims (time, x, y) on `days`, or None.
    """
    prior_days = daily.sel(time=slice(None, fit_end))
    if prior_days.time.size < min_days:
        return None
    prior_noleap = prior_days.convert_calendar("noleap")
    climatology = prior_noleap.groupby("time.dayofyear").mean("time")

    days_noleap = days.convert_calendar("noleap")
    series = climatology.sel(dayofyear=days_noleap.time.dt.dayofyear)
    series = series.drop_vars("dayofyear")
    series = series.convert_calendar("standard", missing=np.nan)
    return series.interpolate_na("time").transpose("time", "x", "y")


def lookback_trend_series(daily, fit_end, days, years=10, min_days=MIN_DAYS):
    """10-yr look-back + linear trend climatology as a daily series on `days`.

    The look-back covers the `years` x 365 days up to `fit_end`. The trend is the
    least-squares slope of the climatological anomaly against time, per cell and day
    of year; each line passes through 0 at that day's mean time, since the anomaly
    has zero mean per day of year. Climatology plus trend is clipped to [0, 1].

    :param daily: Daily concentration, dims (time, x, y).
    :param fit_end: Last day that may be used (inclusive).
    :param days: Target days (real calendar), e.g. from `target_days`.
    :param years: Length of the look-back window (years of 365 days).
    :param min_days: Fewer look-back days give None (early fit ends).
    :return: Climatology with dims (time, x, y) on `days`, or None.
    """
    lookback_start = pd.Timestamp(fit_end) - pd.Timedelta(days=365 * years - 1)
    lookback_days = daily.sel(time=slice(lookback_start, fit_end))
    if lookback_days.time.size < min_days:
        return None
    lookback_noleap = lookback_days.convert_calendar("noleap")

    # Day of year and time in years (365-day calendar) of every look-back day
    lookback_doy = lookback_noleap.time.dt.dayofyear
    lookback_t = lookback_noleap.time.dt.year + (lookback_doy - 1) / 365

    # Daily climatology and the mean time of each day of year
    climatology = lookback_noleap.groupby(lookback_doy).mean("time")
    mean_t = lookback_t.groupby(lookback_doy).mean("time")

    # Least-squares slope (1/yr) of the climatological anomaly per cell and day of year
    anomaly = lookback_noleap.groupby(lookback_doy) - climatology
    dt = lookback_t.groupby(lookback_doy) - mean_t
    slope_num = (anomaly * dt).groupby(lookback_doy).sum("time")
    slope_den = (dt**2).groupby(lookback_doy).sum("time")
    slope = slope_num / slope_den

    # Climatology plus the trend extrapolated to each target day, clipped to [0, 1]
    days_noleap = days.convert_calendar("noleap")
    target_doy = days_noleap.time.dt.dayofyear
    target_t = days_noleap.time.dt.year + (target_doy - 1) / 365
    series = climatology.sel(dayofyear=target_doy) + slope.sel(dayofyear=target_doy) * (
        target_t - mean_t.sel(dayofyear=target_doy)
    )
    series = series.clip(0.0, 1.0).drop_vars("dayofyear")
    series = series.convert_calendar("standard", missing=np.nan)
    return series.interpolate_na("time").transpose("time", "x", "y")


def on_snapshots(series, snapshot_times, window_days=15):
    """A daily series averaged over the windows of consecutive snapshots.

    Each window holds the `window_days` days starting at a snapshot's time stamp.

    :param series: Daily series, dims (time, x, y), from one of the series functions.
    :param snapshot_times: Consecutive snapshot time stamps, `window_days` apart.
    :param window_days: Length of each snapshot window (days).
    :return: Series with dims (time, x, y) on `snapshot_times`.
    """
    series = series.sel(time=slice(snapshot_times[0], None))
    snapshots = series.resample(time=f"{window_days}D").mean()
    return snapshots.sel(time=snapshot_times)


def write_cache(path, climatologies, inputs):
    """Write climatologies to a netCDF file, with the inputs that made them.

    :param path: Output file.
    :param climatologies: Dataset of climatologies.
    :param inputs: Dict of the inputs (strings or numbers), stored as attributes.
    """
    climatologies = climatologies.assign_attrs(
        {f"input_{key}": str(value) for key, value in inputs.items()}
    )
    encoding = {name: {"zlib": True, "complevel": 4} for name in climatologies}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    climatologies.to_netcdf(path, encoding=encoding)


def read_cache(path, inputs):
    """Read cached climatologies if the file exists and was made from `inputs`.

    :param path: Cache file.
    :param inputs: Dict of the inputs the climatologies must have been made from.
    :return: The cached Dataset, or None if the file is missing or its stored
        inputs differ from `inputs`.
    """
    if not os.path.exists(path):
        return None
    cached = xr.load_dataset(path)
    for key, value in inputs.items():
        if cached.attrs.get(f"input_{key}") != str(value):
            return None
    return cached
