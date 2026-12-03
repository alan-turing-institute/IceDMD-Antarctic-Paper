"""
Damped anomaly persistence (DAP): a rank-1 DMD of concentration anomalies.

Our recreation of the co-author's anomaly DMD, without delay embedding and with the
"stable" eigenvalue constraint (Re <= 0, so the anomaly persists or decays). The
anomalies are the fit-window observations minus the
backward-looking all-prior-years climatology. At rank 1, BOPDMD (with its default
projection onto the leading POD mode) fits the leading EOF of the anomalies over the
fit window, with an amplitude b exp(lambda t) fitted to that EOF's time series. The
forecast is climatology + mode x b exp(lambda t), clipped to [0, 1].

This module only forecasts the anomalies of a fitted model. Forming the anomalies,
fitting them and adding the forecast anomaly back to the climatology are written
out in the hindcast loop, so those steps stay visible.

The config format is that of the predictive DMD (`predictive_dmd.read_config` and
`predictive_dmd.bopdmd_settings`), see configs/dap.toml.

- `forecast_anomaly`: the anomaly forecast of a fitted model (real part, unclipped)
- `eigenvalue`: the fitted rank-1 eigenvalue (1/day)
"""


def forecast_anomaly(model, forecast_times):
    """The anomaly forecast of a fitted model: real part, not clipped.

    :param model: Fitted BOPDMD model, without bagging.
    :param forecast_times: Forecast times on the clock of the fit times (days).
    :return: Anomaly forecast, (n_space, n_forecast).
    """
    if model.num_trials > 0:
        raise ValueError("forecast_anomaly() is for models without bagging")
    return model.forecast(forecast_times).real


def eigenvalue(model):
    """The fitted rank-1 eigenvalue (1/day): Re > 0 grows, Re < 0 decays.

    :param model: Fitted BOPDMD model with svd_rank = 1.
    :return: The complex eigenvalue.
    """
    if model.eigs.size != 1:
        raise ValueError(f"expected one eigenvalue, got {model.eigs.size}")
    return complex(model.eigs[0])
