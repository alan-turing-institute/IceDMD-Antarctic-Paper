"""
Backward-looking climatologies of sea ice concentration, used as forecast baselines.

Both baselines use only days up to the fit end, never the forecast years:

- all prior years: the daily climatology of every day from the record start to the
  fit end;
- 10-yr look-back + linear trend: the daily climatology of the last 10 years before
  the fit end, plus a linear trend of the climatological anomaly fitted per cell and
  day of year over the same years and extrapolated to each target day.

Daily climatologies use a 365-day calendar (29 February dropped). They are laid out
on the real calendar of the target days (29 February filled between 28 February and
1 March) and averaged over the same 15 days as each snapshot, so they stay in phase
with the observed snapshots.

- `all_prior_years_series`: all-prior-years climatology as a daily series
- `lookback_trend_series`: 10-yr look-back + trend climatology as a daily series
- `on_snapshots`: a daily series averaged over the snapshot windows
- `write_cache`, `read_cache`: store climatologies with the inputs that made them
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

# Fewer days than this before the fit end give no climatology
MIN_DAYS = 4 * 365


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
