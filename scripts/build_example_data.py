#!/usr/bin/env python
"""
Build the data file of the paper's example forecast at full resolution.

From the full-resolution daily files (scripts/extract_full_resolution.py) and
configs/example.toml, one netCDF on the masked cells with:

- the observed daily concentration from the start of the fit window to the end of
  the record;
- both backward-looking climatologies (all prior years; 10-yr look-back + trend),
  from days up to the fit end only, as daily series from the start of the fit window
  to the end of the forecast;
- the mask and the cell positions, to put the cells back on the 432 x 432 grid.

This file is published with the repo (the full-resolution record is not), so the
example figures can be reproduced from it alone. The climatologies are computed in
blocks of grid rows so that the full record never sits in memory at full resolution.

Usage:

    python build_example_data.py --data-dir ../data/full-resolution \
        --output ../data/example-2022-12-01.nc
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

# Grid rows (x) per block for the climatologies
ROWS_PER_BLOCK = 48


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(os.path.join(REPO_DIR, "configs", "example.toml"), "rb") as f:
        example = tomllib.load(f)
    fit_end = pd.Timestamp(example["fit_end"])
    fit_start = fit_end - pd.Timedelta(days=example["fit_window_days"])
    forecast_end = pd.Timestamp(example["forecast_end"])

    daily = data.open_daily(args.data_dir, example["daily_pattern"])
    record_end = pd.Timestamp(daily.time.values[-1])
    print(f"record: {daily.time.values[0]:.10} to {record_end:%Y-%m-%d}")

    # Fixed mask: mean concentration over the whole record, as for the hindcast
    t_start = time.time()
    mask = data.mask_mean_concentration(daily, example["mask_threshold"])
    print(f"mask: {int(mask.sum())} cells ({time.time() - t_start:.0f} s)")

    # Observations from the start of the fit window to the end of the record
    observed = daily.sel(time=slice(fit_start, None)).load()

    # Climatology target days, past the end of the record up to the forecast end;
    # one margin day each side so a 29 February at the edge can be interpolated
    target = pd.date_range(
        fit_start - pd.Timedelta(days=1), forecast_end + pd.Timedelta(days=1)
    )
    days = xr.DataArray(target, dims="time", coords={"time": target})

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
                "scripts/build_example_data.py."
            ),
            **{f"example_{key}": str(value) for key, value in example.items()},
            "record_end": f"{record_end:%Y-%m-%d}",
        },
    )
    encoding = {
        name: {"zlib": True, "complevel": 4}
        for name in ["observed", "all_prior_years", "lookback_trend"]
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    example_data.to_netcdf(args.output, encoding=encoding)
    print(args.output)


if __name__ == "__main__":
    main()
