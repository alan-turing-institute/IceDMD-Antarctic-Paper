"""
Forecast errors and their summaries by regime.

Errors are computed over the masked cells only (no full-grid MAE). Per forecast
snapshot:

- MAE: mean absolute concentration error over the masked cells;
- SIA error: forecast minus observed sea ice area (10^6 km^2); summaries use its
  absolute value, so errors of opposite sign in different cells can cancel within
  one snapshot but not between snapshots.

Summaries pool all forecast snapshots of all fit ends in a regime (assigned by the
fit end) up to a maximum lead, and report the median, mean and interquartile range.
The mean is there so that outliers (e.g. explosive fits) can't hide behind the
median.

- `mae`: MAE per forecast snapshot
- `sia_error`: SIA error per forecast snapshot
- `regime_statistics`: median, mean and quartiles of an error per regime
"""

import numpy as np
import pandas as pd

from icedmd import data


def mae(forecast, observed):
    """Mean absolute concentration error over the cells, per forecast snapshot.

    :param forecast: Forecast concentration, (n_space, n_time), masked cells only.
    :param observed: Observed concentration, same shape.
    :return: MAE (fraction) per snapshot, (n_time,).
    """
    return np.mean(np.abs(forecast - observed), axis=0)


def sia_error(forecast, observed, cell_area_km2=data.CELL_AREA_KM2):
    """Forecast minus observed sea ice area (10^6 km^2), per forecast snapshot.

    :param forecast: Forecast concentration, (n_space, n_time), masked cells only.
    :param observed: Observed concentration, same shape.
    :param cell_area_km2: Area of one cell in km^2.
    :return: Signed SIA error per snapshot, (n_time,).
    """
    return (forecast - observed).sum(axis=0) * cell_area_km2 / 1e6


def regime_statistics(errors, lead_days, regimes, max_lead_days):
    """Median, mean and interquartile range of an error per regime.

    All snapshots with lead <= `max_lead_days` of all fit ends in a regime are
    pooled. NaN entries (no forecast) are ignored.

    :param errors: Errors, DataArray with dims (fit_end, lead).
    :param lead_days: Lead of each forecast snapshot in days, same dims.
    :param regimes: Dict of regime name -> (start, end) dates; a fit end belongs to
        a regime if start <= fit end < end.
    :param max_lead_days: Longest lead to include (e.g. 365 for the first year).
    :return: DataFrame with one row per regime and the columns median, mean, q25,
        q75 and n (number of snapshots).
    """
    fit_ends = pd.DatetimeIndex(errors.fit_end.values)
    rows = {}
    for name, (start, end) in regimes.items():
        in_regime = (fit_ends >= pd.Timestamp(start)) & (fit_ends < pd.Timestamp(end))
        selected = errors.values[in_regime][
            lead_days.values[in_regime] <= max_lead_days
        ]
        selected = selected[np.isfinite(selected)]
        rows[name] = {
            "median": np.median(selected),
            "mean": np.mean(selected),
            "q25": np.percentile(selected, 25),
            "q75": np.percentile(selected, 75),
            "n": selected.size,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
