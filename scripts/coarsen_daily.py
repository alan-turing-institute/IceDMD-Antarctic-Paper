#!/usr/bin/env python
"""
Coarsen the full-resolution daily sea ice concentration to the 150 km grid.

Provenance only: the coarsened daily files are an intermediate step to the 15-day
file (their 15-day means); this script documents how they were made. It reads the
yearly full-resolution files written by scripts/extract_full_resolution.py
(432 x 432, 25 km) and averages each over 6 x 6 blocks of cells, giving a 72 x 72,
150 km grid. The average is taken over x first and then over y, with missing values
skipped, as in the original data-prep notebook
(Ice_DMD/notebooks/ice-dmd_data-prep.ipynb, data version v2024-09-16). It is
computed in float64 and written as float64, as the original files are.

The full-resolution files are float32, so the result matches the original files to
float32 rounding of the input (the original was coarsened from the pickle).

Usage:

    python coarsen_daily.py --input-dir ../data/full-resolution --output-dir ../data
"""

import argparse
import glob
import os

import xarray as xr

# Cells per block in each direction: 6 x 25 km = 150 km
BLOCK = 6
# Version of the coarsened files, as in icedmd.data.DAILY_PATTERN
VERSION = "v2024-09-16"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "ice-concentration.y*.nc")))
    if not files:
        raise FileNotFoundError(f"No full-resolution files in {args.input_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    for path in files:
        year = os.path.basename(path).split(".")[1]
        output = os.path.join(
            args.output_dir, f"ice-concentration.coarsened.{year}.{VERSION}.nc"
        )
        if os.path.exists(output):
            print(f"{output} exists, skipped")
            continue
        daily = xr.load_dataset(path)[["concentration"]].astype("float64")
        coarsened = (
            daily.coarsen(x=BLOCK, boundary="trim")
            .mean()
            .coarsen(y=BLOCK, boundary="trim")
            .mean()
        )
        coarsened.attrs["description"] = (
            "OSI SAF daily sea ice concentration (fraction of the cell, land as zero "
            f"ice) averaged over {BLOCK} x {BLOCK} cells of the 25 km grid (150 km), "
            "by scripts/coarsen_daily.py"
        )
        coarsened.to_netcdf(output, engine="h5netcdf")
        print(output, flush=True)


if __name__ == "__main__":
    main()
