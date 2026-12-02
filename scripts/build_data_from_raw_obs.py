#!/usr/bin/env python
"""
Build all data files of the paper from the raw observations.

Reads Antarctic_years_1989_2024i.pkl (OSI SAF v2.0 daily sea ice concentration on
the 432 x 432, 25 km grid, 1989-01-01 to 2024-07-14; on Zenodo, see data/README.md)
and writes into data/:

1. land-mask.nc: 1 = ocean, 0 = land, on the 432 x 432 grid.
2. coarsened-15day.all-years.v2024-09-20.nc: the 15-day snapshots of the hindcast
   and the mrCOSTS analysis. Each day is averaged over 6 x 6 blocks of cells (x
   first, then y), giving a 72 x 72, 150 km grid, and the days are averaged over
   consecutive 15-day windows from 1989-01-01 (the last window holds only
   2024-07-11 to 2024-07-14). Computed in float64 from the pickle, as in the
   original data-prep notebook (Ice_DMD/notebooks/ice-dmd_data-prep.ipynb).
3. example-2022-12-01.nc: the data of the example forecast at full resolution
   (configs/example.toml), on the cells whose mean concentration over the record
   exceeds the mask threshold: the observed daily concentration from the start of
   the fit window to the end of the record, and both backward-looking climatologies
   (all prior years; 10-yr look-back + trend) from days up to the fit end only, as
   daily series from the start of the fit window to the end of the forecast.
   Computed in float32, which halves the memory of the full-resolution record.

The pickle holds, in order: the land mask (True on land), an ice mask, one array of
daily concentration (day, x, y) per year from 1989 (float64, fraction of the cell,
land as zero ice), monthly and weekly means, and the x and y coordinates. Each
year's days start on 1 January; the number of days is that year's array length.
Only the land mask, the daily arrays and the coordinates are used. dill loads the
whole pickle into memory (about 23 GB); it has been run on a 16 GB laptop.

Usage:

    python build_data_from_raw_obs.py
"""

import os
import time
import tomllib

import dill
import numpy as np
import pandas as pd
import xarray as xr

from icedmd import climatology, data, utils

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PICKLE = os.path.join(REPO_DIR, "data", "Antarctic_years_1989_2024i.pkl")
OUTPUT_DIR = os.path.join(REPO_DIR, "data")
CONFIG_DIR = os.path.join(REPO_DIR, "configs")

FIRST_YEAR = 1989
# Cells per block in each direction: 6 x 25 km = 150 km
BLOCK = 6
# Grid rows (x) per block for the full-resolution climatologies
ROWS_PER_BLOCK = 48


def main():
    with open(os.path.join(CONFIG_DIR, "example.toml"), "rb") as f:
        example = tomllib.load(f)

    t_start = time.time()
    with open(PICKLE, "rb") as f:
        land, _, years, _, _, x, y = dill.load(f)
    del _
    print(f"loaded {len(years)} years in {time.time() - t_start:.0f} s", flush=True)
    times = [
        pd.date_range(f"{FIRST_YEAR + n_year}-01-01", periods=days.shape[0], freq="1D")
        for n_year, days in enumerate(years)
    ]

    write_land_mask(land, x, y)
    del land

    # Coarsen each year from the float64 arrays, then keep the full-resolution
    # record in float32 for the example
    coarsened = []
    for n_year, (days, days_time) in enumerate(zip(years, times)):
        coarsened.append(coarsen_year(days, days_time, x, y))
        years[n_year] = days.astype("float32")
    del days
    write_snapshots(coarsened, [days_time.size for days_time in times])
    del coarsened

    write_example(years, times, x, y, example)


def write_land_mask(land, x, y):
    """land-mask.nc: 1 = ocean, 0 = land, as in the data-prep notebook."""
    land_mask = xr.Dataset({"mask": (["x", "y"], land)}, coords={"x": x, "y": y})
    land_mask = xr.where(land_mask, 0, 1)
    land_mask.attrs["description"] = (
        "Land mask of the 432 x 432, 25 km grid: 1 = ocean, 0 = land; "
        "by scripts/build_data_from_raw_obs.py"
    )
    output = os.path.join(OUTPUT_DIR, "land-mask.nc")
    land_mask.to_netcdf(output)
    print(output, flush=True)


def coarsen_year(days, days_time, x, y):
    """One year of daily concentration averaged over 6 x 6 blocks (x, then y)."""
    year = xr.Dataset(
        {"concentration": (["time", "x", "y"], days)},
        coords={"time": days_time, "x": x, "y": y},
    )
    return (
        year.coarsen(x=BLOCK, boundary="trim")
        .mean()
        .coarsen(y=BLOCK, boundary="trim")
        .mean()
    )


def write_snapshots(coarsened, year_lengths):
    """The 15-day snapshot file from the coarsened years.

    As in the data-prep notebook, the coarsened days are read as one dask chunk per
    year and averaged over 15-day windows.
    """
    daily = xr.concat(coarsened, dim="time").chunk({"time": tuple(year_lengths)})
    snapshots = daily.resample(time="15D").mean().compute()
    snapshots.attrs["description"] = (
        "OSI SAF sea ice concentration (fraction of the cell, land as zero ice) "
        f"averaged over {BLOCK} x {BLOCK} cells of the 25 km grid (150 km) and over "
        "consecutive 15-day windows from the record start (time stamp: first day of "
        "the window); by scripts/build_data_from_raw_obs.py"
    )
    output = os.path.join(OUTPUT_DIR, data.SNAPSHOT_FILE)
    snapshots.to_netcdf(output)
    print(output, flush=True)


def write_example(years, times, x, y, example):
    """The example forecast data at full resolution (float32)."""
    fit_end = pd.Timestamp(example["fit_end"])
    fit_start = fit_end - pd.Timedelta(days=example["fit_window_days"])
    forecast_end = pd.Timestamp(example["forecast_end"])

    # The full-resolution record as one lazy array, one dask chunk per 365 days of
    # each year, without copying the yearly arrays
    daily = xr.concat(
        [
            xr.DataArray(
                days,
                dims=["time", "x", "y"],
                coords={"time": days_time, "x": x, "y": y},
                name="concentration",
            ).chunk({"time": 365})
            for days, days_time in zip(years, times)
        ],
        dim="time",
    ).fillna(0)
    record_end = pd.Timestamp(daily.time.values[-1])

    # Fixed mask: mean concentration over the whole record, as for the hindcast
    t_start = time.time()
    mask = data.mask_mean_concentration(daily, example["mask_threshold"])
    print(f"mask: {int(mask.sum())} cells ({time.time() - t_start:.0f} s)", flush=True)

    # Observations from the start of the fit window to the end of the record
    observed = daily.sel(time=slice(fit_start, None)).load()

    # Climatology target days, past the end of the record up to the forecast end;
    # one margin day each side so a 29 February at the edge can be interpolated
    target = pd.date_range(
        fit_start - pd.Timedelta(days=1), forecast_end + pd.Timedelta(days=1)
    )
    days = xr.DataArray(target, dims="time", coords={"time": target})

    # Climatologies in blocks of grid rows, to limit memory
    blocks = {"all_prior_years": [], "lookback_trend": []}
    for row_start in range(0, daily.x.size, ROWS_PER_BLOCK):
        rows = slice(row_start, row_start + ROWS_PER_BLOCK)
        block = daily.isel(x=rows).sel(time=slice(None, fit_end)).load()
        block_mask = mask.isel(x=rows).values
        all_prior = climatology.all_prior_years_series(
            block, fit_end, days, example["min_climatology_days"]
        )
        lookback_trend = climatology.lookback_trend_series(
            block,
            fit_end,
            days,
            example["lookback_trend_years"],
            example["min_climatology_days"],
        )
        for name, series in [
            ("all_prior_years", all_prior),
            ("lookback_trend", lookback_trend),
        ]:
            series = series.sel(time=slice(fit_start, forecast_end))
            blocks[name].append(utils.to_space_time(series.values, block_mask))
        print(f"rows {row_start}-{row_start + ROWS_PER_BLOCK - 1} done", flush=True)

    # Cells in the order of utils.to_space_time over the whole grid (row-major)
    climatology_time = pd.date_range(fit_start, forecast_end)
    cell_x, cell_y = np.nonzero(mask.values)
    example_data = xr.Dataset(
        {
            "observed": (
                ["cell", "time"],
                utils.to_space_time(observed.values, mask.values).astype("float32"),
            ),
            "all_prior_years": (
                ["cell", "climatology_time"],
                np.concatenate(blocks["all_prior_years"]).astype("float32"),
            ),
            "lookback_trend": (
                ["cell", "climatology_time"],
                np.concatenate(blocks["lookback_trend"]).astype("float32"),
            ),
            "mask": (["x", "y"], mask.values),
        },
        coords={
            "time": observed.time.values,
            "climatology_time": climatology_time,
            "x": mask.x.values,
            "y": mask.y.values,
            "cell_x": ("cell", cell_x),
            "cell_y": ("cell", cell_y),
        },
        attrs={
            "description": (
                "Example forecast data at full resolution (432 x 432, 25 km): "
                "observed daily concentration (fraction) from the start of the fit "
                "window to the end of the record, and the backward-looking "
                "climatologies (days up to the fit end only) as daily series from "
                "the start of the fit window to the end of the forecast, on the "
                "masked cells (cell_x, cell_y index the grid). See "
                "scripts/build_data_from_raw_obs.py."
            ),
            **{f"example_{key}": str(value) for key, value in example.items()},
            "record_end": f"{record_end:%Y-%m-%d}",
        },
    )
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name in ["observed", "all_prior_years", "lookback_trend"]
    }
    output = os.path.join(OUTPUT_DIR, f"example-{fit_end:%Y-%m-%d}.nc")
    example_data.to_netcdf(output, encoding=encoding)
    print(output, flush=True)


if __name__ == "__main__":
    main()
