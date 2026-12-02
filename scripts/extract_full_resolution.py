#!/usr/bin/env python
"""
Extract the full-resolution daily sea ice concentration from the pickle.

Provenance only: needs Antarctic_years_1989_2024i.pkl, which is not published with
this repo. The pickle holds OSI SAF concentration on the 432 x 432, 25 km grid, one
array of (day, x, y) per year from 1989, plus a land mask and the x, y coordinates.
It is loaded once (dill cannot load lazily, so this needs memory for the whole
file) and written as one compressed netCDF per year, which can then be read lazily.

Each year's days start on 1 January; the number of days is that year's array length
(leap days included). Concentration is written as float32 (fraction, 0-1), as in
the pickle, with land as zero ice.

Usage:

    python extract_full_resolution.py --pickle ../data/Antarctic_years_1989_2024i.pkl \
        --output-dir ../data
"""

import argparse
import os
import time

import dill
import numpy as np
import pandas as pd
import xarray as xr

FIRST_YEAR = 1989
VERSION = "v2026-11-27"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--pickle", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    t_start = time.time()
    with open(args.pickle, "rb") as f:
        # Order as in notebooks/ice-dmd_data-prep.ipynb of Ice_DMD
        land, _, years, _, _, x, y = dill.load(f)
    print(f"loaded {len(years)} years in {time.time() - t_start:.0f} s")
    del land

    os.makedirs(args.output_dir, exist_ok=True)
    for n_year, concentration in enumerate(years):
        year = FIRST_YEAR + n_year
        output = os.path.join(
            args.output_dir, f"ice-concentration.y{year}.{VERSION}.nc"
        )
        if os.path.exists(output):
            print(f"{output} exists, skipped")
            continue
        time_index = pd.date_range(
            f"{year}-01-01", periods=concentration.shape[0], freq="1D"
        )
        ds = xr.Dataset(
            {
                "concentration": (
                    ["time", "x", "y"],
                    np.asarray(concentration, dtype="float32"),
                )
            },
            coords={"time": time_index, "x": x, "y": y},
            attrs={
                "description": (
                    "OSI SAF daily sea ice concentration (fraction of the cell, "
                    "land as zero ice) on the 432 x 432, 25 km grid, extracted "
                    "from Antarctic_years_1989_2024i.pkl by "
                    "scripts/extract_full_resolution.py"
                ),
            },
        )
        encoding = {
            "concentration": {
                "zlib": True,
                "complevel": 4,
                "chunksizes": (min(31, concentration.shape[0]), x.size, y.size),
            }
        }
        ds.to_netcdf(output, encoding=encoding, engine="h5netcdf")
        print(f"{output} ({concentration.shape[0]} days)", flush=True)


if __name__ == "__main__":
    main()
