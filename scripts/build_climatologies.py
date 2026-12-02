#!/usr/bin/env python
"""
Build the cache of backward-looking climatologies for the hindcast.

For every fit end of the hindcast grid (configs/hindcast.toml), both baselines of
`icedmd.climatology` are computed from days up to the fit end only and averaged over
the fit and forecast snapshots, on the masked cells. The cache is a generated file,
not kept in git. It is rebuilt when its stored inputs differ from the current ones,
or with --recompute.

Usage:

    python build_climatologies.py --data-dir ../data [--recompute]
"""

import argparse
import os
import sys
import time
import tomllib

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from icedmd import climatology, data, utils  # noqa: E402

REPO_DIR = os.path.join(os.path.dirname(__file__), "..")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data-dir", default=os.path.join(REPO_DIR, "data"))
    parser.add_argument(
        "--cache", default=os.path.join(REPO_DIR, "data", "climatology-cache.nc")
    )
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    with open(os.path.join(REPO_DIR, "configs", "hindcast.toml"), "rb") as f:
        settings = tomllib.load(f)

    # Daily record in memory, its 15-day snapshots and the fixed mask
    daily = data.open_daily(args.data_dir).load()
    snapshots = data.snapshots_15day(daily)
    mask = data.mask_mean_concentration(snapshots, settings["mask_threshold"])
    record_start = pd.Timestamp(daily.time.values[0])
    record_end = pd.Timestamp(daily.time.values[-1])

    # Only the settings the climatologies depend on (not e.g. the regimes)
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
        "daily_files": data.DAILY_PATTERN,
        "record": f"{record_start:%Y-%m-%d} to {record_end:%Y-%m-%d}",
        "masked_cells": int(mask.sum()),
        **{key: settings[key] for key in climatology_settings},
    }
    if not args.recompute and climatology.read_cache(args.cache, inputs) is not None:
        print(f"cache up to date: {args.cache}")
        return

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
            snapshots.time.values,
            fit_end,
            settings["fit_window_days"],
            settings["forecast_days"],
        )
        fit_start = fit_end - pd.Timedelta(days=settings["fit_window_days"])
        if fit_start < record_start:
            continue
        if forecast_times.size < settings["min_forecast_snapshots"]:
            continue
        snapshot_times = np.concatenate([fit_times, forecast_times])
        days = climatology.target_days(daily.time, snapshot_times)

        all_prior = climatology.all_prior_years_series(
            daily, fit_end, days, settings["min_climatology_days"]
        )
        lookback_trend = climatology.lookback_trend_series(
            daily,
            fit_end,
            days,
            settings["lookback_trend_years"],
            settings["min_climatology_days"],
        )
        if all_prior is None or lookback_trend is None:
            continue

        rows.append(
            {
                "fit_end": fit_end,
                "snapshot_time": snapshot_times,
                "n_fit": fit_times.size,
                "all_prior_years": utils.to_space_time(
                    climatology.on_snapshots(all_prior, snapshot_times).values,
                    mask.values,
                ),
                "lookback_trend": utils.to_space_time(
                    climatology.on_snapshots(lookback_trend, snapshot_times).values,
                    mask.values,
                ),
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
                "Backward-looking climatologies (days up to each fit end only) on "
                "the fit snapshots (first n_fit) and forecast snapshots of each fit "
                "end, masked cells in the order of utils.to_space_time; see "
                "icedmd.climatology and scripts/build_climatologies.py"
            ),
        },
    )
    climatology.write_cache(args.cache, cache, inputs)
    print(args.cache)


if __name__ == "__main__":
    main()
