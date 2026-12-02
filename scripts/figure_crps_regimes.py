#!/usr/bin/env python
"""
CRPS of the first-year SIA forecasts per regime, ranked as in SIPN South.

One panel per regime of the fit end, with one horizontal bar per hindcast output
(climatology baselines, predictive DMD configs, DAP), sorted from the best (top) to
the worst. All forecasts are single members, so the CRPS of a forecast is its
|SIA error| (10^6 km^2). The bar is its mean (default, as is usual for the CRPS) or
median over all forecast snapshots with lead <= max_lead_days (configs/hindcast.toml)
of all fit ends in the regime. Layout after the last figure of the SIPN South
analyses (https://fmassonn.github.io/sipn-south.github.io/analyses/).

Run scripts/run_hindcast.py first.

Usage:

    python figure_crps_regimes.py [--results-dir ../results] [--statistic median]
"""

import argparse
import os
import sys
import tomllib

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import xarray as xr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from icedmd import evaluate  # noqa: E402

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

# Hindcast outputs, labels and colours (as in figure_regime_summary.py)
OUTPUTS = {
    "climatology-all-prior-years": ("Climatology, all prior years", "#BBBBBB"),
    "climatology-lookback-trend": ("Climatology, 10-yr + trend", "#66CCEE"),
    "baseline": ("IceDMD", "#4477AA"),
    "none": ("IceDMD, no constraints or initial guess", "#CCBB44"),
    "naive-auto-rank": ("BOPDMD defaults, automatic rank", "#EE6677"),
    "dap": ("DAP", "#228833"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--results-dir", default=os.path.join(REPO_DIR, "results"))
    parser.add_argument("--figure-dir", default=os.path.join(REPO_DIR, "figures"))
    parser.add_argument("--statistic", choices=["mean", "median"], default="mean")
    args = parser.parse_args()

    with open(os.path.join(REPO_DIR, "configs", "hindcast.toml"), "rb") as f:
        hindcast = tomllib.load(f)
    regimes = hindcast["regimes"]

    # CRPS of a one-member forecast = |SIA error|; one row per output, one column
    # per regime
    labels = [label for label, _ in OUTPUTS.values()]
    colours = [colour for _, colour in OUTPUTS.values()]
    crps = np.zeros((len(OUTPUTS), len(regimes)))
    for n_out, name in enumerate(OUTPUTS):
        ds = xr.load_dataset(os.path.join(args.results_dir, f"hindcast.{name}.nc"))
        stats = evaluate.regime_statistics(
            abs(ds.sia_error), ds.lead_days, regimes, hindcast["max_lead_days"]
        )
        crps[n_out] = stats[args.statistic].values

    fig, axes = plt.subplots(
        2, 2, figsize=(7.0, 4.5), sharex=True, layout="constrained"
    )
    for n_regime, (ax, regime) in enumerate(zip(axes.flat, regimes)):
        regime_crps = crps[:, n_regime]
        order = np.argsort(regime_crps)
        y = np.arange(len(order))
        ax.barh(y, regime_crps[order], height=1, color=[colours[i] for i in order])
        # Label each bar to its right; dark text, since the light bar colours are
        # hard to read as text
        for yi, i in zip(y, order):
            ax.text(
                regime_crps[i] + 0.02 * crps.max(),
                yi,
                f"{labels[i]} ({regime_crps[i]:.2f})",
                va="center",
                fontsize=6,
                color="0.2",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5),
            )
        ax.invert_yaxis()
        ax.set_yticks([])
        ax.grid(visible=False)
        ax.set_title(regime, loc="left")
    # Room to the right of the longest bar for its label
    axes[0, 0].set_xlim(0, 2.0 * crps.max())
    for ax in axes[1]:
        ax.set_xlabel("CRPS = |SIA error| (10$^6$ km$^2$)")
    fig.suptitle(
        f"CRPS of SIA, {args.statistic} over all forecasts with lead ≤ "
        f"{hindcast['max_lead_days']} days, by regime of the fit end"
    )

    os.makedirs(args.figure_dir, exist_ok=True)
    for extension in ["png", "pdf"]:
        output = os.path.join(
            args.figure_dir, f"hindcast-regime-crps-{args.statistic}.{extension}"
        )
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(output)


if __name__ == "__main__":
    main()
