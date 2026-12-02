#!/usr/bin/env python
"""
Extract the full-resolution daily sea ice concentration from the pickle.

# @Claude, what I would like to do instead of all of this processing across multiple
files is to give users the option to create all of the relevant files directly
through this script. All data should be located in this repo. Large files are not
included but reproducible from the original data which are available through Zenodo.

Full pipeline for creating the data in the paper. This requires the
Antarctic_years_1989_2024i.pkl, which is not published with this repo (see README). The
pickle holds OSI SAF concentration on the 432 x 432, 25 km grid, one array of (day,
x, y) per year from Jan 1989 until July 2024, plus a land mask and the x,
y coordinates.

@Claude, I don't believe this. I just opened up the file on this laptop. I want you
to instead propose a plan for investigating building the coarsened data directly from
the loaded pickle object.
It is loaded once (dill cannot load lazily, so this needs memory for the whole
file) and written as one compressed netCDF per year, which can then be read lazily.

Each year's days start on 1 January; the number of days is that year's array length
(leap days included). Concentration is written as float32 (fraction, 0-1), as in
the pickle, with land as zero ice.

Usage:

    python extract_full_resolution.py
"""

import os
import time

import dill
import numpy as np
import pandas as pd
import xarray as xr

REPO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PICKLE = os.path.join(REPO_DIR, "data", "Antarctic_years_1989_2024i.pkl")
OUTPUT_DIR = os.path.join(REPO_DIR, "data", "full-resolution")

FIRST_YEAR = 1989
VERSION = "v2026-11-27"


def main():
    t_start = time.time()
    with open(PICKLE, "rb") as f:
        land, _, years, _, _, x, y = dill.load(f)
    print(f"loaded {len(years)} years in {time.time() - t_start:.0f} s")
    # @Claude, since we are re-creating the pipeline of processing, then the land-mask
    # should be saved here instead of deleted.
    del land

    # e.g.,
    # os.chdir("/home/karl/Dropbox/ESPRIT/proj/notebooks/Ice_DMD/data/")
    # ds_mask = xr.Dataset(
    #     {
    #         "mask": (["x", "y"], m),
    #     },
    #     coords={
    #         "x": x,
    #         "y": y,
    #     },
    # )
    # ds_mask = xr.where(ds_mask, 0, 1)
    # ds_mask.mask.plot()
    # ds_mask.to_netcdf(f"land-mask.nc")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for n_year, concentration in enumerate(years):
        year = FIRST_YEAR + n_year
        output = os.path.join(OUTPUT_DIR, f"ice-concentration.y{year}.{VERSION}.nc")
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


# @Claude, my preferred outcome is to directly build the coarsened and full
# example data in a single file. It would be a way for reviewers and future users to
# directly recreate the results from the raw observations.

if __name__ == "__main__":
    main()
