# Data

Put the input files in this folder. The two small mrCOSTS inputs are in git; the
others are on Zenodo (link to follow).

## Inputs

| File | Size | Used by | Source |
|------|------|---------|--------|
| `ice-concentration.coarsened.y1989.v2024-09-16.nc` ... `y2024` | ~15 MB per year (514 MB) | hindcast (`build_climatologies.py`, `run_hindcast.py`) | Zenodo |
| `example-2022-12-01.nc` | 294 MB | example, Figs 6–8 (`run_example.py`, figure scripts) | Zenodo |
| `coarsened-15day.all-years.v2024-09-20.nc` | 36 MB | mrCOSTS notebook (Figs 1–5, S1) | git |
| `land-mask.nc` | 1.5 MB | mrCOSTS notebook | git |
| `mrcosts fits/*.nc` | 320 MB | mrCOSTS notebook (`fit = False`) | Zenodo |

- The coarsened daily files hold OSI SAF daily sea ice concentration (fraction of
  the cell, land as zero ice), averaged over 6 x 6 cells of the 25 km grid (150 km).
- The example file holds the full-resolution (25 km) daily data of the masked cells
  around the example fit end, with both backward-looking climatologies precomputed
  from the full record, since the full-resolution record is not published.
- The mrCOSTS figures come from the saved fits. Refitting (`fit = True` in the
  notebook) with the pinned PyDMD gives somewhat different results.

## Generated

These are rebuilt by the scripts and not published:

- `climatology-cache.nc`: the hindcast climatologies (`build_climatologies.py`).
- `../results/`: hindcast and example outputs (`run_hindcast.py`, `run_example.py`).
  The small hindcast outputs are in git.

## Provenance (not needed to reproduce the figures)

All inputs derive from `Antarctic_years_1989_2024i.pkl` (22 GB, OSI SAF
concentration on the 432 x 432, 25 km grid, 1989–2024;
[Zenodo](https://doi.org/10.5281/zenodo.19679650)), made from OSI SAF v2.0
([DOI](http://dx.doi.org/10.15770/EUM_SAF_OSI_0008)). It adds nothing for these
results. The processing chain:

1. `extract_full_resolution.py`: the pickle to yearly full-resolution files
   (`full-resolution/ice-concentration.y*.v2026-11-27.nc`).
2. `coarsen_daily.py`: those files to the coarsened daily files.
3. `build_example_data.py`: those files to `example-2022-12-01.nc`.

The 15-day file for mrCOSTS is the 15-day mean of the coarsened daily files.
