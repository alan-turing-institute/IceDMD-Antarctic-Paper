"""
Hindcast of damped anomaly persistence (DAP) over the common fit ends.

At every fit end of the climatology cache (the 125 fit ends shared by all models and
baselines), the anomalies from the all-prior-years climatology over the fit window
are fit with a rank-1 DMD and forecast; the forecast anomaly is added to the
climatology of the forecast snapshots and clipped. The anomaly steps are written out
here rather than hidden in `dap`.

- `run`: the DAP hindcast of one config, as an xarray Dataset
"""

import numpy as np
import pandas as pd
import xarray as xr
from pydmd import BOPDMD

from icedmd import dap, data, evaluate, predictive_dmd, utils


def run(snapshots, cache, hindcast, config, config_name):
    """DAP hindcast over the fit ends of the cache.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param cache: Climatology cache (scripts/build_climatologies.py); gives the fit
        ends, the mask, the fit and forecast snapshots of each fit end and the
        all-prior-years climatology on them.
    :param hindcast: Hindcast settings (configs/hindcast.toml).
    :param config: Model config (configs/dap.toml) with model = "dap".
    :param config_name: Name of the config, stored in the output.
    :return: Dataset with dims (fit_end, lead) and (fit_end,).
    """
    if config["model"] != "dap":
        raise ValueError(f"{config_name} is not a dap config")
    settings = predictive_dmd.bopdmd_settings(config)
    mask = cache.mask.values
    n_ends = cache.fit_end.size
    # Longest forecast (number of forecast snapshots) over the fit ends
    n_snapshots = cache.snapshot_time.notnull().sum("snapshot")
    n_lead = int((n_snapshots - cache.n_fit).max())

    mae = np.full((n_ends, n_lead), np.nan)
    sia = np.full((n_ends, n_lead), np.nan)
    anomaly_sia = np.full((n_ends, n_lead), np.nan)
    obs_sia = np.full((n_ends, n_lead), np.nan)
    lead_days = np.full((n_ends, n_lead), np.nan)
    target_time = np.full((n_ends, n_lead), np.datetime64("NaT"), "datetime64[ns]")
    eig = np.full(n_ends, np.nan, dtype=complex)

    for n_end, fit_end in enumerate(cache.fit_end.values):
        fit_times, forecast_times = data.fit_and_forecast_times(
            snapshots.time.values,
            fit_end,
            hindcast["fit_window_days"],
            hindcast["forecast_days"],
        )
        n_fit, n_fc = fit_times.size, forecast_times.size
        if not np.array_equal(
            cache.snapshot_time[n_end, : n_fit + n_fc].values,
            np.concatenate([fit_times, forecast_times]),
        ):
            raise ValueError(f"{fit_end}: snapshots differ from the cache")
        fit_obs = utils.to_space_time(snapshots.sel(time=fit_times).values, mask)
        forecast_obs = utils.to_space_time(
            snapshots.sel(time=forecast_times).values, mask
        )

        # All-prior-years climatology on the fit and forecast snapshots
        climatology_fit = cache.all_prior_years[n_end, :n_fit].values.T
        climatology_forecast = cache.all_prior_years[
            n_end, n_fit : n_fit + n_fc
        ].values.T

        # Anomalies over the fit window
        anomaly = fit_obs - climatology_fit

        # Clock in days from the first fit snapshot; lead from the last fit snapshot
        t0 = pd.Timestamp(fit_times[0])
        fit_days = (pd.DatetimeIndex(fit_times) - t0).days.values.astype(float)
        forecast_days = (pd.DatetimeIndex(forecast_times) - t0).days.values
        forecast_days = forecast_days.astype(float)

        # Rank-1 DMD of the anomalies, its forecast added to the climatology, clipped
        model = BOPDMD(**settings)
        model.fit(anomaly, fit_days)
        anomaly_forecast = dap.forecast_anomaly(model, forecast_days)
        forecast = utils.clip_concentration(climatology_forecast + anomaly_forecast)

        mae[n_end, :n_fc] = evaluate.mae(forecast, forecast_obs)
        sia[n_end, :n_fc] = forecast.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        anomaly_sia[n_end, :n_fc] = (
            anomaly_forecast.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        )
        obs_sia[n_end, :n_fc] = forecast_obs.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        lead_days[n_end, :n_fc] = forecast_days - fit_days[-1]
        target_time[n_end, :n_fc] = forecast_times
        eig[n_end] = dap.eigenvalue(model)

    return xr.Dataset(
        {
            "mae": (["fit_end", "lead"], mae),
            "sia": (["fit_end", "lead"], sia),
            "sia_error": (["fit_end", "lead"], sia - obs_sia),
            "anomaly_sia": (["fit_end", "lead"], anomaly_sia),
            "obs_sia": (["fit_end", "lead"], obs_sia),
            "lead_days": (["fit_end", "lead"], lead_days),
            "target_time": (["fit_end", "lead"], target_time),
            "eig_real": ("fit_end", eig.real),
            "eig_imag": ("fit_end", eig.imag),
        },
        coords={"fit_end": cache.fit_end.values, "lead": np.arange(1, n_lead + 1)},
        attrs={
            "model": "dap",
            "config": config_name,
            "description": (
                "Hindcast of damped anomaly persistence (rank-1 DMD of the anomalies "
                "from the all-prior-years climatology): per forecast snapshot the "
                "MAE over the masked cells (fraction), the SIA, its error against "
                "the observations and the SIA of the unclipped anomaly term "
                "(10^6 km^2); the rank-1 eigenvalue in 1/day. See "
                "icedmd.hindcast_dap."
            ),
        },
    )
