#!/usr/bin/env python
"""
Build the cache of backward-looking climatologies for the hindcast.

For every fit end of the hindcast grid (configs/hindcast.toml), both baselines of
`icedmd.climatology` are computed from the 15-day snapshots the fit uses (stamped on
or before the fit end) on the fit and forecast snapshots, on the masked cells. The
cache is a generated file, not kept in git, rebuilt on every run (a few seconds); the
settings it was made from are stored as attributes.

Usage:

    python build_climatologies.py
"""

import os
import time
import tomllib

import numpy as np
import pandas as pd
import xarray as xr

from icedmd import climatology, data, utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR = os.path.join(REPO_DIR, "data")
CACHE = os.path.join(REPO_DIR, "data", "climatology-cache.nc")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")


def main():
    with open(os.path.join(CONFIG_DIR, "hindcast.toml"), "rb") as f:
        settings = tomllib.load(f)

    # 15-day snapshots, the fixed mask and the snapshots on the masked cells
    snapshots = data.open_snapshots(DATA_DIR)
    mask = data.mask_mean_concentration(snapshots, settings["mask_threshold"])
    snapshot_cells = utils.to_space_time(snapshots.values, mask.values).T
    snapshot_times = snapshots.time.values
    record_start = pd.Timestamp(snapshot_times[0])

    # The settings the climatologies depend on (not e.g. the regimes), for the record
    climatology_settings = [
        "fit_end_first",
        "fit_end_last",
        "fit_end_frequency",
        "fit_window_days",
        "forecast_days",
        "min_forecast_snapshots",
        "min_climatology_days",
        "mask_threshold",
        "lookback_trend_years",
    ]
    inputs = {
        "snapshot_file": data.SNAPSHOT_FILE,
        "record": f"{record_start:%Y-%m-%d} to {data.RECORD_END}",
        "masked_cells": int(mask.sum()),
        **{key: settings[key] for key in climatology_settings},
    }

    fit_ends = pd.date_range(
        settings["fit_end_first"],
        settings["fit_end_last"],
        freq=settings["fit_end_frequency"],
    )

    # One row per usable fit end; snapshots are the fit window then the forecast
    rows = []
    t_start = time.time()
    for fit_end in fit_ends:
        fit_times, forecast_times = data.fit_and_forecast_times(
            snapshot_times,
            fit_end,
            settings["fit_window_days"],
            settings["forecast_days"],
        )
        fit_start = fit_end - pd.Timedelta(days=settings["fit_window_days"])
        if fit_start < record_start:
            continue
        if forecast_times.size < settings["min_forecast_snapshots"]:
            continue
        target_times = np.concatenate([fit_times, forecast_times])

        all_prior = climatology.all_prior_years_snapshots(
            snapshot_cells,
            snapshot_times,
            data.RECORD_END,
            fit_end,
            target_times,
            settings["min_climatology_days"],
        )
        lookback_trend = climatology.lookback_trend_snapshots(
            snapshot_cells,
            snapshot_times,
            data.RECORD_END,
            fit_end,
            target_times,
            settings["lookback_trend_years"],
            settings["min_climatology_days"],
        )
        if all_prior is None or lookback_trend is None:
            continue

        rows.append(
            {
                "fit_end": fit_end,
                "snapshot_time": target_times,
                "n_fit": fit_times.size,
                "all_prior_years": all_prior.T,
                "lookback_trend": lookback_trend.T,
            }
        )
    print(f"{len(rows)} fit ends, {time.time() - t_start:.0f} s")

    # Pad to a common number of snapshots per fit end
    n_cells = int(mask.sum())
    n_snapshots = max(row["snapshot_time"].size for row in rows)
    shape = (len(rows), n_snapshots, n_cells)
    all_prior_years = np.full(shape, np.nan, dtype="float32")
    lookback_trend = np.full(shape, np.nan, dtype="float32")
    snapshot_time = np.full(
        (len(rows), n_snapshots), np.datetime64("NaT"), "datetime64[ns]"
    )
    for n_row, row in enumerate(rows):
        n = row["snapshot_time"].size
        all_prior_years[n_row, :n] = row["all_prior_years"].T
        lookback_trend[n_row, :n] = row["lookback_trend"].T
        snapshot_time[n_row, :n] = row["snapshot_time"]

    cache = xr.Dataset(
        {
            "all_prior_years": (["fit_end", "snapshot", "cell"], all_prior_years),
            "lookback_trend": (["fit_end", "snapshot", "cell"], lookback_trend),
            "snapshot_time": (["fit_end", "snapshot"], snapshot_time),
            "n_fit": ("fit_end", [row["n_fit"] for row in rows]),
            "mask": (["x", "y"], mask.values),
        },
        coords={
            "fit_end": [row["fit_end"] for row in rows],
            "x": mask.x.values,
            "y": mask.y.values,
        },
        attrs={
            "description": (
                "Backward-looking climatologies (snapshots up to each fit end only) "
                "on the fit snapshots (first n_fit) and forecast snapshots of each fit "
                "end, masked cells in the order of utils.to_space_time; see "
                "icedmd.climatology and scripts/build_climatologies.py"
            ),
        },
    )
    climatology.write_cache(CACHE, cache, inputs)
    print(CACHE)


if __name__ == "__main__":
    main()
