"""Export the exact manuscript figures and tables from previously computed results."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import difflib
import glob
import hashlib
from pathlib import Path
import re

import numpy as np

import manuscript_tables
import plot_manuscript_figures as art
from run_preflib_rank_monotonicity import RULE
from src.preflib_io import PREFLIB_COMMIT
from summarize_experiments import check_strict_identities, load_runs, load_stage1


REFERENCE = Path(__file__).resolve().parent / "reproduction"
FIGURES = tuple(f"Fig{i}.eps" for i in range(1, 7))
TABLES = tuple(f"Table{i}.tex" for i in range(1, 6))


def load_reference_runs(directory):
    keys = [(c, n, "tau") for c in art.CULTURES for n in art.SIZES]
    keys += [(c, 1001, "tau") for c in ("ic", "strict_blocs")]
    keys += [(c, 1000, "alpha") for c in art.BLOCS]
    runs = []
    for c, n, sweep in keys:
        path = directory / f"experiments_{c}_n{n}_{sweep}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run the full synthetic experiment suite first")
        run, = load_runs(glob.escape(str(path)))
        shape = (1, 10000, 21) if sweep == "tau" else (13, 10000, 1)
        targets = run.data["target_share"]
        if ((run.culture, run.n, run.sweep) != (c, n, sweep)
                or run.data["winners"].shape[:3] != shape
                or int(run.data["n_candidates"]) != 12
                or targets.shape != (shape[2],)
                or not np.isfinite(targets[:-1]).all()
                or not np.isnan(targets[-1])):
            raise ValueError(f"{path}: not a complete manuscript run (do not use smoke output)")
        check_strict_identities(run)
        runs.append(run)
    return runs


def load_reference_stage1(path):
    rows = load_stage1(path)
    with (REFERENCE / "preflib_manifest.csv").open(encoding="utf-8", newline="") as manifest:
        expected = Counter((r["path"], int(r["n_voters"]), rule)
                           for r in csv.DictReader(manifest) for rule in RULE.values())
    actual = Counter((f"datasets/{r['dataset']}/{r['file']}", r["n_voters"], r["rule"])
                     for r in rows)
    if actual != expected:
        raise ValueError(f"{path}: PrefLib profiles, ballot counts or relations differ from the manifest")
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(out):
    return "".join(f"{digest(out / name)}  {name}\n" for name in (*FIGURES, *TABLES))


def table_blocks(tex):
    """Return complete inline table environments keyed by their manuscript label."""
    found = {}
    for match in re.finditer(r"(?ms)^\\begin\{table\}.*?^\\end\{table\}$", tex):
        block = match.group()
        labels = re.findall(r"\\label\{tab:([^}]+)\}", block)
        if len(labels) != 1 or labels[0] in found:
            raise ValueError("Expected one unique tab: label per LaTeX table")
        found[labels[0]] = block + "\n"
    if tuple(found) != manuscript_tables.LABELS:
        raise ValueError(f"Unexpected manuscript table order or labels: {list(found)}")
    return found


def compare_to_manuscript(out, tex_path):
    tex = tex_path.read_text(encoding="utf-8")
    figure_names = tuple(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", tex))
    if tuple(Path(name).name for name in figure_names) != FIGURES:
        raise ValueError(f"{tex_path}: expected Fig1.eps through Fig6.eps in order")
    for name, ref in zip(FIGURES, figure_names, strict=True):
        path = tex_path.parent / ref
        if not path.is_file():
            path = tex_path.parent / "figures" / ref
        if (out / name).read_bytes() != path.read_bytes():
            raise ValueError(f"{name}: EPS differs from {path}")
    expected = table_blocks(tex)
    for label, file in zip(manuscript_tables.LABELS, TABLES, strict=True):
        generated = (out / file).read_text(encoding="utf-8")
        if generated != expected[label]:
            diff = difflib.unified_diff(expected[label].splitlines(), generated.splitlines(),
                                        f"main.tex (tab:{label})", file, lineterm="")
            raise ValueError("\n".join(diff))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic-dir", type=Path, default=Path("output/synthetic"))
    parser.add_argument("--stage1", type=Path, default=Path("output/preflib_rank_monotonicity_stage1.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/preflib"))
    parser.add_argument("--out-dir", type=Path, default=Path("output/manuscript"))
    parser.add_argument("--check", action="store_true", help="require a match to the reference hashes")
    parser.add_argument("--manuscript", type=Path, help="also compare to the specified main.tex and its EPS files")
    args = parser.parse_args()

    try:
        runs = load_reference_runs(args.synthetic_dir)
        stage1 = load_reference_stage1(args.stage1)
        burlington = args.cache / PREFLIB_COMMIT / art.graph.FILE
        if not burlington.is_file():
            raise FileNotFoundError(f"{burlington}: populate the PrefLib cache before exporting")
        tau = {(r.culture, r.n): r for r in runs if r.sweep == "tau"}
        alpha = {r.culture: r for r in runs if r.sweep == "alpha"}
        manuscript_tables.render_tables(runs, stage1, args.out_dir)
        art.render_figures(tau, alpha, burlington, args.out_dir)

        hashes = manifest(args.out_dir)
        (args.out_dir / "SHA256SUMS").write_text(hashes, encoding="ascii", newline="\n")
        print(f"Wrote six EPS figures and five LaTeX tables to {args.out_dir}")
        if args.check:
            reference = (REFERENCE / "manuscript_artifacts.sha256").read_text(encoding="ascii")
            if hashes != reference:
                mismatch = [line.split()[-1] for line in hashes.splitlines()
                            if line not in reference.splitlines()]
                raise ValueError(f"reference manifest differs ({', '.join(mismatch) or 'manifest ordering'})")
            print("All 11 artifacts match the reference hashes")
        if args.manuscript:
            compare_to_manuscript(args.out_dir, args.manuscript)
            print("All six EPS files and all five complete table blocks match the manuscript")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
