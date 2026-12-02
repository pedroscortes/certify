# Effect ranges and certificates for linear Gaussian models with equal error variances

Code for anytime-valid inference in a linear Gaussian structural equation model with equal error variances when the causal
order is unknown:

- `sim/certsim/certificate.py`, `certificate_sf.py`: the two-node direction certificate (fixed prior scale, and prior scale
  from the first three rows);
- `sim/certsim/ancestral.py`: the ancestral certificate for d nodes (subset recursions, order mixture or inverse-Wishart
  numerator, Helmert rows for an unknown mean);
- `sim/certsim/range.py`, `range3.py`: the range R_n of the total effect of one variable on another (closed form at d = 2,
  search over order classes at d = 3), with the Strieder and Drton (2023) set and the two-step report as comparators;
  `sim_d3/general_d.py` is a plain-Python version of the range for d >= 4, used for timings only;
- `sim/certsim/ratio.py`: the variance-ratio report (boundary c_n(alpha), the bounds on the ratio of error variances that
  each direction needs, and the test of the class);
- `sim/certsim/comparators.py`: fixed-n and split comparators.

`sim/certsim/rank.py` is imported by the simulation kernels; the rank certificate itself is in `../certify`.

## Requirements

Python 3.10 with the versions in `../requirements.txt` (numpy, scipy, numba, pandas, matplotlib); pytest for the tests.
Every run is single-threaded: `source sim/env.sh` first (it also puts the numba cache under `~/.cache/certsim_numba`).
Boundary tables of `ratio.py` are computed on first use and cached in `sim/certsim/tables/`.

## Tests

    cd sim; source env.sh
    python3 -m pytest -p no:cacheprovider tests
    python3 tests/mutation_check.py      # deliberate direction and scale errors; each must make the tests fail

## Simulations

All runs write under `sim/out/` and resume from finished blocks.

    cd sim; source env.sh
    for e in anc range_fixed range_paths reportA; do python3 run_design.py $e --shard 0 --nshards 1; python3 merge.py $e; done
    for e in i level iii; do python3 run.py $e --full; done
    python3 run_sf.py range_split; python3 merge_sf.py range_split
    python3 scaling.py check; python3 scaling.py run; python3 scaling.py table
    python3 cost.py                      # cost of the design in core-hours

`run_design.py` takes `--pilot` for a small configuration and `--shard k --nshards K` to split an experiment over processes.
Seeds are fixed per experiment, cell and block (`SeedSequence`), so results do not depend on the number of shards.

## Tables and figures

From `reproduce/`, after the simulations:

| Script | Reads | Writes |
|---|---|---|
| `make_sim.py` | `../sim/out` | figures `sim_times.pdf`, `sim_ranges.pdf`; simulation tables in `tables/src/`; `tables/sim_numbers.txt` |
| `make_fig_effect.py` | simulates (a few minutes) | `figures/fig_effect.pdf` |
| `make_realdata.py` | `../realdata/results` | `figures/fig_realdata.pdf`, table of the 62 public pairs |
| `make_tables.py` | `tables/src`, after `cp ../sim/out/scaling/table_scaling.tex tables/src/scaling.tex` | main-text and supplement versions of the tables |
| `sim_gs/gs.py`, `sim_gs/summarize.py` | `../sim/out/design/full/range_paths` | group-sequential comparator, `sim_gs/tables/sim_gs.tex` |
| `application/code/range_b.py` | lt_spice_v1 (seconds) | `application/results/range_b.json`: the effect range R_n(r0) and the readings with r0 widened by the calibration error |
| `application/code/make_tables_app.py`, `make_fig_app.py` | `application/results` (after `range_b.py`) | application tables, `figures/fig_app_ratio.pdf` |

`sim_gs/gs.py --cell c` runs one of the seven cells (one process per cell); `summarize.py` checks the regenerated paths
against the stored raw blocks before it writes the table.

## Data

Nothing is redistributed here; place the files in the folders below.

Public pairs (`realdata/`). `realdata/code/load.py` reads `realdata/downloads/`. From `realdata/`:

    mkdir -p results
    python3 -I code/run.py > results/run_out.txt          # writes results/pairs.csv and results/summary.csv
    python3 -I code/extra.py > results/extra_out.txt

Sources: the Tübingen cause-effect pairs
(webdav.tuebingen.mpg.de/cause-effect, `downloads/tuebingen/`), Causal Chamber `lt_interventions_standard_v1` (CC BY 4.0,
`downloads/chamber/`), Rdatasets (vincentarelbundock.github.io/Rdatasets: quantreg, Ecdat, carData, agridat, MASS,
HistData, openintro, causaldata, AER, fivethirtyeight; `downloads/rd/`), UCI data sets 320, 374 and 890 (`downloads/uci/`),
NOAA USCRN daily01 (`downloads/uscrn/`), USGS NWIS (`downloads/usgs/`) and FRED series WCOILWTICO and GASREGW
(`downloads/fred/`). The pairs and their sources are listed in the supplement of the article.

Application (`reproduce/application/`). The data set `lt_spice_v1` (version 1.0, released 28 April 2026) of the Causal
Chamber project, licence CC BY 4.0: download
https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_spice_v1.zip (md5
47a2be5bd43ec5e098a15ea91bd2e60d) and unzip it in a folder `<data dir>` (it creates `<data dir>/lt_spice_v1`). From
`reproduce/` run

    python3 -I application/code/pilot.py <data dir>/lt_spice_v1 application
    python3 -I application/code/pilot_readings.py <data dir>/lt_spice_v1 application
    python3 -I application/code/analysis_b.py <data dir>/lt_spice_v1 application
    python3 -I application/code/diagnostics_b.py <data dir>/lt_spice_v1 application
    python3 -I application/code/range_b.py <data dir>/lt_spice_v1 application

The scripts write `application/results/`, read by the table and figure scripts, and `pilot.py` also writes
`application/PILOT_REPORT.txt`. Section numbers in the comments refer to the written protocol of the analysis, which is
available from the authors.
