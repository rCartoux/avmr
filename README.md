# AV–MR reproducibility package

This package implements approval voting with multiple runoffs (AV–MR) and
compares it with other voting rules on synthetic profiles. It also checks an
approval-independent bound on rank-monotonicity violations on PrefLib data.
The [methods](METHODS.md) define the rules, profile generators, and metrics.

## Setup

Use CPython 3.12.10 and the pinned numerical and plotting dependencies below
to match the environment used to check this package. Run commands from the
repository root.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-reproduction.txt -e ".[dev]"
```

On Windows the venv puts the interpreter in `Scripts`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-reproduction.txt -e ".[dev]"
```

## Run the experiments

```bash
# Generate the PrefLib diagnostics and Burlington majority graphs.
# The first run downloads the selected files into data/preflib/.
.venv/bin/python run_preflib_rank_monotonicity.py
.venv/bin/python plot_burlington_majority_graphs.py

# Quick synthetic pipeline check; writes to output/synthetic/smoke/.
bash run_experiments.sh --smoke-test

# All 12 synthetic runs, then tables and figures under output/synthetic/.
bash run_experiments.sh

# To run the simulations and the summary as separate steps:
bash run_experiments.sh --simulations-only
.venv/bin/python summarize_experiments.py
```

On Windows use the PowerShell port, which runs the same experiments in the same
order and writes the same files (`-SmokeTest` is a fast end-to-end check that
keeps its output under `output/synthetic/smoke/`):

```powershell
.\run_experiments.ps1 -SmokeTest
.venv\Scripts\python run_preflib_rank_monotonicity.py
.venv\Scripts\python plot_burlington_majority_graphs.py
.\run_experiments.ps1

# To run the simulations and the summary as separate steps:
.\run_experiments.ps1 -Workers 8 -SimulationsOnly
.venv\Scripts\python summarize_experiments.py
```

The full synthetic runs can take hours. Set `WORKERS` in Bash or use
`-Workers` in PowerShell to control the worker count (wrappers default
to 4). For a single configuration, see `python run_experiments.py --help`.

| Output | Location |
|---|---|
| PrefLib graph diagnostics and regenerated manifest | `output/preflib_rank_monotonicity.md`, `_stage1.csv`, `_manifest.csv` (same prefix) |
| Burlington graph and illustrative cutoff outcomes, by PrefLib candidate ID | `output/figures/figure_burlington_graphs.png` and console |
| Synthetic archives and logs | `output/synthetic/experiments_*.npz`, `output/synthetic/logs/` |
| Synthetic summaries and compact tables | `output/synthetic/summary.md`, `output/synthetic/diagnostic_tables.md` |
| Rank-monotonicity and agreement plots (PNG and PDF) | `output/synthetic/figures/` |

The synthetic summary includes the PrefLib group table if
`output/preflib_rank_monotonicity_stage1.csv` exists. For archives or PrefLib
results in custom locations, see `python summarize_experiments.py --help`.
Older archives can still be summarized, but those without `largest_bloc`
do not provide rounded bloc statistics.

## Archived run parameters and source data

- [`reproduction/simulation_parameters.csv`](reproduction/simulation_parameters.csv)
  records the seed, sample sizes, and full-precision thresholds extracted from
  the 12 reference runs. Each row specifies one indexed `(alpha, tau)`
  combination; `alpha` is the bloc concentration parameter κ. The target
  approval share is blank for the fixed `tau = 1/m` point. The full runs
  recalibrate the grids; the smoke test uses a smaller calibration sample.
- The scripts pin [PrefLib-Data at commit `03f5a88`](https://github.com/PrefLib/PrefLib-Data/tree/03f5a88df70668ea0ab30062562fd57bf721d360).
  The cache is namespaced by that commit. Raw profiles are fetched from
  PrefLib and are not redistributed here.
- [`reproduction/preflib_manifest.csv`](reproduction/preflib_manifest.csv)
  lists the 809 included files. `n_voters` counts all ballots with multiplicity,
  while `n_active` omits ballots that are indifferent among all candidates
  after encoding. Running the PrefLib analysis regenerates this manifest at
  `output/preflib_rank_monotonicity_manifest.csv`.

## Tests

```bash
.venv/bin/python -m pytest
```

On Windows: `.venv\Scripts\python -m pytest`.
