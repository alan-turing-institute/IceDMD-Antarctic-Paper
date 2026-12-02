# Data

Put the input files in this folder. The 15-day file and the land mask are in git. The example data are built from the raw observations (below), and the mrCOSTS fits are on Zenodo (to be uploaded).

## Inputs

| File | Size | Used by | Source                                  |
|------|------|---------|-----------------------------------------|
| `coarsened-15day.all-years.v2024-09-20.nc` | 36 MB | hindcast (`build_climatologies.py`, `run_hindcast.py`), mrCOSTS notebook (Figs 1–5, S1) | git, or built from the raw observations |
| `example-2022-12-01.nc` | 294 MB | example, Figs 6–8 (`run_example.py`, figure scripts) | Built from the raw observations         |
| `land-mask.nc` | 1.5 MB | mrCOSTS notebook, Fig 8 | git, or built from the raw observations |
| `mrCOSTS fits/*.nc` | 320 MB | mrCOSTS notebook (`fit = False`) | Zenodo (to be uploaded)                 |

- The 15-day file holds OSI SAF sea ice concentration (fraction of the cell, land as zero ice), averaged over 6 x 6 cells of the 25 km grid (150 km) and over consecutive 15-day windows from 1989-01-01; the last window holds only 2024-07-11 to 2024-07-14.
- The example file holds the full-resolution (25 km) daily data of the masked cells around the example fit end, with both backward-looking climatologies precomputed from the full record, so the example forecast and its figures only need this file once it is built.
- The mrCOSTS figures come from the saved fits. Refitting (`fit = True` in the notebook) with the pinned PyDMD gives somewhat different results.

## Generated

These are rebuilt by the scripts and not published:

- `climatology-cache.nc`: the hindcast climatologies (`build_climatologies.py`).
- `../results/`: hindcast and example outputs (`run_hindcast.py`, `run_example.py`). The small hindcast outputs are in git.

## Building the data from the raw observations

The raw observations are `Antarctic_years_1989_2024i.pkl` (23 GB, OSI SAF v2.0 daily concentration on the 432 x 432, 25 km grid, 1989-01-01 to 2024-07-14; [Zenodo](https://doi.org/10.5281/zenodo.19679650)), made from OSI SAF v2.0 ([DOI](http://dx.doi.org/10.15770/EUM_SAF_OSI_0008)). Put the pickle in this folder and run, from `scripts/`:

```bash
python build_data_from_raw_obs.py
```

It writes `land-mask.nc`, the 15-day file and `example-2022-12-01.nc` into this folder. The land mask and the 15-day file come out identical to the files in git (checked bit for bit), and the example data identical to the file used for the paper. It takes about 2 minutes and loads the whole pickle into memory (it has been run on a 16 GB laptop).
