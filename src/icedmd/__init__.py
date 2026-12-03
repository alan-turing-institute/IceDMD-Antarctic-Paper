"""
icedmd: forecasts of Antarctic sea ice concentration for the IceDMD paper.

The package exists only to reproduce the paper's figures and analysis.

- `data`: daily data, 15-day snapshots, mask, sea ice area
- `utils`: small common operations (clipping, reshapes)
- `climatology`: backward-looking climatology baselines and their cache
- `predictive_dmd`: the IceDMD model, configured by configs/*.toml
- `dap`: damped anomaly persistence, a rank-1 DMD of anomalies
- `evaluate`: forecast errors and their summaries by regime
"""
