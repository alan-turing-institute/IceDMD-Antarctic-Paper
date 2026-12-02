#!/usr/bin/env python
"""
Run the hindcast of one or more model configs and of the climatology baselines.

Each model config (configs/<name>.toml) is run with icedmd.hindcast_dmd or
icedmd.hindcast_dap, according to its `model` entry, over the fit ends of the
climatology cache, and written to <output-dir>/hindcast.<name>.nc. With
--climatology, the two climatology baselines of the cache are scored on the same
forecast snapshots and written to <output-dir>/hindcast.climatology-<name>.nc.

Build the climatology cache first (scripts/build_climatologies.py).

Usage:

    python run_hindcast.py --data-dir ../data --cache ../data/climatology-cache.nc \
        --config baseline none naive-auto-rank dap --climatology
"""

import argparse
import os
import sys
import time
import tomllib
import warnings

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from icedmd import (  # noqa: E402
    data,
    evaluate,
    hindcast_dap,
    hindcast_dmd,
    predictive_dmd,
    utils,
)

REPO_DIR = os.path.join(os.path.dirname(__file__), "..")

# PyDMD warnings that carry no information for these fits
warnings.filterwarnings("ignore", message="Input data condition number")
warnings.filterwarnings("ignore", message="Initial trial of Optimized DMD failed")


def score_climatology(snapshots, cache, name):
    """Errors of one cached climatology on the forecast snapshots of each fit end.

    :param snapshots: 15-day snapshots, dims (time, x, y).
    :param cache: Climatology cache.
    :param name: Variable of the cache, "all_prior_years" or "lookback_trend".
    :return: Dataset with dims (fit_end, lead), as the model hindcasts.
    """
    mask = cache.mask.values
    n_snapshots = cache.snapshot_time.notnull().sum("snapshot")
    n_lead = int((n_snapshots - cache.n_fit).max())
    shape = (cache.fit_end.size, n_lead)
    mae = np.full(shape, np.nan)
    sia = np.full(shape, np.nan)
    obs_sia = np.full(shape, np.nan)
    lead_days = np.full(shape, np.nan)
    target_time = np.full(shape, np.datetime64("NaT"), "datetime64[ns]")
    for n_end in range(cache.fit_end.size):
        n_fit = int(cache.n_fit[n_end])
        times = cache.snapshot_time[n_end].values
        forecast_times = times[n_fit:][~np.isnat(times[n_fit:])]
        n_fc = forecast_times.size
        forecast_obs = utils.to_space_time(
            snapshots.sel(time=forecast_times).values, mask
        )
        climatology = cache[name][n_end, n_fit : n_fit + n_fc].values.T

        mae[n_end, :n_fc] = evaluate.mae(climatology, forecast_obs)
        sia[n_end, :n_fc] = climatology.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        obs_sia[n_end, :n_fc] = forecast_obs.sum(axis=0) * data.CELL_AREA_KM2 / 1e6
        lead_days[n_end, :n_fc] = (
            (forecast_times - times[n_fit - 1]) / np.timedelta64(1, "D")
        ).astype(float)
        target_time[n_end, :n_fc] = forecast_times
    return xr.Dataset(
        {
            "mae": (["fit_end", "lead"], mae),
            "sia": (["fit_end", "lead"], sia),
            "sia_error": (["fit_end", "lead"], sia - obs_sia),
            "obs_sia": (["fit_end", "lead"], obs_sia),
            "lead_days": (["fit_end", "lead"], lead_days),
            "target_time": (["fit_end", "lead"], target_time),
        },
        coords={"fit_end": cache.fit_end.values, "lead": np.arange(1, n_lead + 1)},
        attrs={
            "model": "climatology",
            "config": name,
            "description": (
                f"Climatology baseline '{name}' (backward-looking, from the cache of "
                "scripts/build_climatologies.py) scored on the forecast snapshots: "
                "MAE over the masked cells (fraction), SIA and its error "
                "(10^6 km^2). See scripts/run_hindcast.py."
            ),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data-dir", default=os.path.join(REPO_DIR, "data"))
    parser.add_argument(
        "--cache", default=os.path.join(REPO_DIR, "data", "climatology-cache.nc")
    )
    parser.add_argument("--output-dir", default=os.path.join(REPO_DIR, "results"))
    parser.add_argument("--config", nargs="*", default=[])
    parser.add_argument("--climatology", action="store_true")
    args = parser.parse_args()

    with open(os.path.join(REPO_DIR, "configs", "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    if not os.path.exists(args.cache):
        raise FileNotFoundError(f"{args.cache}: run build_climatologies.py first")
    cache = xr.load_dataset(args.cache)
    snapshots = data.snapshots_15day(data.open_daily(args.data_dir))
    os.makedirs(args.output_dir, exist_ok=True)

    for name in args.config:
        config = predictive_dmd.read_config(
            os.path.join(REPO_DIR, "configs", f"{name}.toml")
        )
        t_start = time.time()
        if config["model"] == "predictive_dmd":
            result = hindcast_dmd.run(snapshots, cache, hindcast, config, name)
        elif config["model"] == "dap":
            result = hindcast_dap.run(snapshots, cache, hindcast, config, name)
        else:
            raise ValueError(f"{name}: unknown model {config['model']}")
        # The full config, for the record
        with open(os.path.join(REPO_DIR, "configs", f"{name}.toml")) as f:
            result.attrs["config_toml"] = f.read()
        output = os.path.join(args.output_dir, f"hindcast.{name}.nc")
        result.to_netcdf(output)
        print(f"{output} ({time.time() - t_start:.0f} s)")

    if args.climatology:
        for name in ["all_prior_years", "lookback_trend"]:
            result = score_climatology(snapshots, cache, name)
            output = os.path.join(
                args.output_dir, f"hindcast.climatology-{name.replace('_', '-')}.nc"
            )
            result.to_netcdf(output)
            print(output)


if __name__ == "__main__":
    main()
