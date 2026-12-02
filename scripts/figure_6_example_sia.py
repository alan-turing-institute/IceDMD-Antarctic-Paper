#!/usr/bin/env python
"""
Figure 6: sea ice area of the example forecast at full resolution.

Over the forecast period only (from the day after the example fit end): observed
SIA and the SIA forecast of IceDMD (without and with bagging; the band is the central
95% of the bagged members' SIA), DAP and both backward-looking climatologies.

Run scripts/run_example.py first.

Usage:

    python figure_6_example_sia.py --example-data ../data/example-2022-12-01.nc
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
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
    "icedmd_bagging": ("IceDMD with bagging (mean, 95% of members)", "#4477AA", "--"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--example-data", required=True)
    parser.add_argument(
        "--results", default=os.path.join(REPO_DIR, "results", "example-2022-12-01.nc")
    )
    parser.add_argument("--figure-dir", default=os.path.join(REPO_DIR, "figures"))
    args = parser.parse_args()

    result = xr.load_dataset(args.results)
    example = xr.load_dataset(args.example_data)
    cell_area_km2 = float(result.attrs["example_cell_area_km2"])
    forecast_time = result.forecast_time.values

    fig, ax = plt.subplots(figsize=(7.0, 2.8))

    # Bagging band: central 95% of the members' SIA
    low, high = np.percentile(result.icedmd_bagging_member_sia, [2.5, 97.5], axis=0)
    ax.fill_between(forecast_time, low, high, color="#4477AA", alpha=0.2, linewidth=0)

    for name, (label, colour, style) in FORECASTS.items():
        ax.plot(
            forecast_time,
            result[f"{name}_sia"],
            color=colour,
            linestyle=style,
            linewidth=1.2,
            label=label,
        )

    # Observations over the forecast period, thicker than the forecasts
    observed = example.observed.sel(time=slice(forecast_time[0], None))
    observed_sia = observed.sum("cell") * cell_area_km2 / 1e6
    ax.plot(observed.time, observed_sia, color="black", linewidth=1.8, label="Observed")

    ax.set_ylabel("Sea ice area (10$^6$ km$^2$)")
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
        output = os.path.join(args.figure_dir, f"figure-6-example-sia.{extension}")
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
