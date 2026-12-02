#!/usr/bin/env python
"""
Figure 7: concentration error of the example forecast at full resolution.

Daily MAE over the masked cells (percentage points) of IceDMD (without and with
bagging; the bagged line is the ensemble mean), DAP and both backward-looking
climatologies, from the example fit end to the end of the observations. The map
dates of Figure 8 are marked.

Run scripts/run_example.py first.

Usage:

    python figure_7_example_mae.py
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tomllib
import xarray as xr

REPO_DIR = os.path.join(os.path.dirname(__file__), "..")

# Set the plot style from the seaborn library
sns.set_style("whitegrid")
context = "paper"
sns.set_context(context, font_scale=0.8)

# Tol bright color scheme reordered to put my favorite colors first
tol_bright_reorder = [
    "#4477AA",
    "#CCBB44",
    "#EE6677",
    "#228833",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
]
sns.set_palette(sns.color_palette(tol_bright_reorder))

# Forecasts, legend labels, colours and line styles (as in the regime figure)
FORECASTS = {
    "climatology_all_prior_years": ("Climatology, all prior years", "#BBBBBB", "-"),
    "climatology_lookback_trend": ("Climatology, 10-yr + trend", "#66CCEE", "-"),
    "dap": ("DAP", "#228833", "-"),
    "icedmd": ("IceDMD", "#4477AA", "-"),
    "icedmd_bagging": ("IceDMD with bagging (ensemble mean)", "#4477AA", "--"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--results", default=os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
    )
    parser.add_argument("--figure-dir", default=os.path.join(REPO_DIR, "figures"))
    args = parser.parse_args()

    result = xr.load_dataset(args.results)
    with open(os.path.join(REPO_DIR, "configs", "example.toml"), "rb") as f:
        example = tomllib.load(f)
    observed = np.isfinite(result.observed_sia.values)
    forecast_time = result.forecast_time.values[observed]

    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for name, (label, colour, style) in FORECASTS.items():
        ax.plot(
            forecast_time,
            100 * result[f"{name}_mae"].values[observed],
            color=colour,
            linestyle=style,
            linewidth=1.2,
            label=label,
        )
    for date in example["map_dates"]:
        ax.axvline(pd.Timestamp(date), color="0.5", linestyle=":", linewidth=0.8)

    ax.set_ylabel("MAE (percentage points)")
    ax.set_xlim(forecast_time[0], forecast_time[-1])
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=7,
    )
    fig.tight_layout()

    os.makedirs(args.figure_dir, exist_ok=True)
    for extension in ["png", "pdf"]:
        output = os.path.join(args.figure_dir, f"figure-7-example-mae.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
