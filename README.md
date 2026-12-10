# AV–MR reproducibility package

This package implements both majority variants of approval voting with
multiple runoffs (AV–MR) and compares them with other voting rules on
synthetic profiles. It also checks an approval-independent bound on
rank-monotonicity violations on PrefLib data.
The [methods](METHODS.md) define the rules, profile generators, and metrics.

## Setup

Use CPython 3.12.10 and the dependencies pinned in
[`requirements-reproduction.txt`](requirements-reproduction.txt) to match the
environment used to check this package. Run commands from the repository root.

On Linux or macOS:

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
# The PrefLib diagnostics use weak orders without assigning approvals.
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
.venv\Scripts\python -X utf8 run_preflib_rank_monotonicity.py
.venv\Scripts\python -X utf8 plot_burlington_majority_graphs.py
.\run_experiments.ps1 -SmokeTest
.\run_experiments.ps1

# To run the simulations and the summary as separate steps:
.\run_experiments.ps1 -Workers 8 -SimulationsOnly
.venv\Scripts\python -X utf8 summarize_experiments.py
```

The full synthetic runs can take hours. Both wrappers default to 4 workers
unless `WORKERS` is set; PowerShell also accepts `-Workers` to override it.
For a single configuration, pass `run_experiments.py --help` to the venv
interpreter (use `-X utf8` for direct runs on Windows).

| Output | Location |
|---|---|
| PrefLib graph diagnostics and regenerated manifest | `output/preflib_rank_monotonicity.md`, `_stage1.csv`, `_stage2.csv`, `_manifest.csv` (same prefix) |
| Burlington graph and illustrative cutoff outcomes, labeled with candidate names from PrefLib | `output/figures/figure_burlington_graphs.png` and console |
| Synthetic archives and logs | `output/synthetic/experiments_*.npz`, `output/synthetic/logs/` |
| Synthetic summaries and compact tables | `output/synthetic/summary.md`, `output/synthetic/diagnostic_tables.md` |
| Diagnostic rank-monotonicity and agreement plots (PNG and PDF, not the manuscript artwork) | `output/synthetic/figures/` |
| Exact manuscript artwork and LaTeX tables | `output/manuscript/Fig1.eps`–`Fig6.eps`, `Table1.tex`–`Table5.tex` |

The default PrefLib run writes only a header to `_stage2.csv`. The optional
`--approval-cutoffs` mode evaluates hypothetical cutoffs only on profiles
that pass the graph condition; it is not used for the paper's PrefLib results.

The synthetic summary includes the PrefLib group table if
`output/preflib_rank_monotonicity_stage1.csv` exists. For archives or PrefLib
results in custom locations, pass `summarize_experiments.py --help` to the
venv interpreter.
Older archives can still be summarized, but those without `largest_bloc`
do not provide rounded bloc statistics.

## Reproduce the exact manuscript artifacts

After `run_preflib_rank_monotonicity.py` and the **full** synthetic runs, run:

```bash
.venv/bin/python reproduce_manuscript.py --check
```

On Windows use `.\.venv\Scripts\python -X utf8 reproduce_manuscript.py --check`.
This step also works with existing full-run archives (`--synthetic-dir`), the
PrefLib stage-1 CSV (`--stage1`), and the pinned input cache (`--cache`). It does
not rerun simulations or download files. The exporter is self-contained and
does not read the manuscript unless you request the optional comparison.

The six EPS files are the actual manuscript artwork, including the vector
Burlington diagram. The five LaTeX files contain complete table environments
with the same rows, rounding, captions, and headers as the manuscript: simulation
settings, PrefLib diagnostics, acyclic defeat, and the two rank-monotonicity
tables. Use the table fragments within the manuscript (their references and
table numbering require its LaTeX context).

`--check` compares all eleven SHA-256 hashes against the checked-in
[`manuscript_artifacts.sha256`](reproduction/manuscript_artifacts.sha256). Byte
identity was verified in the pinned Windows reference environment. To also compare
with a manuscript checkout, add `--manuscript PATH/TO/paper/main.tex`; this
checks the EPS bytes and the complete inline table blocks in manuscript order.

## Archived run parameters and source data

- [`reproduction/simulation_parameters.csv`](reproduction/simulation_parameters.csv)
  records the seed, sample sizes, and full-precision thresholds extracted from
  the 12 reference runs. Each row specifies one indexed `(alpha, tau)`
  combination; `alpha` is the bloc concentration parameter κ. The target
  approval share is blank for the fixed `tau = 1/m` point. The scripts do not
  read this CSV: the threshold sweeps recalibrate the grids from the fixed
  seed. The smoke test uses a smaller calibration sample for those sweeps.
  Concentration (`alpha`) sweeps use only `tau = 1/m`, so both the CSV and
  newly generated archives record `n_calibration=0` for those runs.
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
