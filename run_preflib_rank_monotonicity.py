"""Rank-monotonicity check of AV-MR on PrefLib election and political-poll data.

For AV-MR (absolute majority) and AV-MR_R (relative majority):

1. **Graph condition** (default). Each PrefLib file is read
   as a weak-order profile (rankings: unranked candidates tied at the bottom;
   categorical scores: one level per category). The bound checks whether
   an unshielded candidate can reach a shielded one. A file that fails it
   admits no violation for the AV-MR variant, whatever the approvals.
2. **Approval-dependent filter** (optional, ``--approval-cutoffs``), only for
   (file, relation) pairs that pass the graph condition. This sensitivity
   analysis imputes approvals; they are not part of the source data. For
   each cutoff, grades approve the top c levels (c = 1 .. levels - 1);
   rankings approve the candidates in the top k indifference classes,
   never the voter's bottom class (k = 1 .. m - 1). The filter checks whether
   an unshielded candidate can reach a strictly less-approved winner. It does
   not search for raises.

Datasets (full elections only, unweighted, PrefLib multiplicities):

* political elections: Irish 2002, Glasgow 2007, Burlington, Aspen,
  Berkeley, Minneapolis, Oakland, Pierce, San Francisco, San Leandro,
  Takoma Park, UK Labour leadership 2010, Vermont 2014, NSW 2015-2023;
* organisational elections: Debian, ERS, APA;
* political polls: CSES, Voter Autrement in situ (scores, 3+ categories) and
  online 2017/2022 (scores, MJ, IRV, Borda), French IRV experiments, Vote
  Pluriel 2012, Proto French Election ratings (00029).

Approval-only files are skipped: under relative majority the relation orders
candidates by approval score, and the absolute relation is a subgraph of it.
Neither can have a cycle, so the graph condition fails.

Usage:
    .venv/bin/python run_preflib_rank_monotonicity.py [--cache data/preflib] \
        [-o output/preflib_rank_monotonicity]
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.preflib_io import PREFLIB_COMMIT, PreflibFile, fetch, list_files, read
from src.rank_monotonicity import vulnerability_filter, graph_diagnostics
from src.voting_rules_v2 import (
    MAJORITY_KINDS,
    _approval_scores,
    _build_pairwise_matrix,
    _majority_relation,
    _non_abstaining_mask,
)

RULE = {"absolute": "AV-MR", "relative": "AV-MR_R"}


@dataclass(frozen=True)
class Spec:
    series: str
    ext: str
    group: str


SPECS = (
    *(Spec(s, e, "political election") for s, e in [
        ("00001", "soi"), ("00005", "toi"), ("00008", "soi"), ("00016", "toi"),
        ("00017", "toi"), ("00018", "soi"), ("00019", "toi"), ("00020", "toi"),
        ("00021", "toi"), ("00022", "toi"), ("00023", "toi"), ("00030", "soi"),
        ("00031", "toc"), ("00058", "soi")]),
    *(Spec(s, e, "organisational election") for s, e in [
        ("00002", "soi"), ("00007", "soi"), ("00028", "soi")]),
    *(Spec(s, e, "political poll") for s, e in [
        ("00067", "soi"), ("00071", "cat"), ("00072", "soi"), ("00073", "cat"),
        ("00073", "soi"), ("00074", "soi"), ("00029", "dat")]),
)


@dataclass
class Election:
    dataset: str
    group: str
    file: PreflibFile
    grades: bool  # levels are a fixed grade scale (cat, ratings) rather than ranks
    n_levels: int  # grade scale size (grades only)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def read_proto_ratings(path: Path) -> PreflibFile:
    """00029 (Proto French Election Ratings): one 'Rating of X' column per candidate.

    Ratings are integers from 0; -1 (no input) is merged with the lowest rating.
    """
    with open(path, encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [r for r in reader if r]
    cols = [i for i, h in enumerate(header) if h.startswith("Rating of ")]
    names = [header[i].removeprefix("Rating of ") for i in cols]
    ratings = np.array([[float(r[i]) for i in cols] for r in rows])
    missing = int((ratings < 0).sum())
    levels = np.maximum(ratings, 0.0)
    return PreflibFile(path.name, "Proto French Election ratings", "cat", names, levels,
                       np.ones(len(levels)), [], missing)


def load_elections(cache: Path) -> tuple[list[Election], list[str]]:
    paths = list_files(cache)
    elections, skipped = [], []
    for spec in SPECS:
        files = sorted(p for p in paths if p.startswith("datasets/")
                       and re.search(rf"/{spec.series}-\d+\.{spec.ext}$", p))
        for p in files:
            local = fetch(p, cache)
            dataset = p.split("/")[1]
            if spec.ext == "dat":
                f = read_proto_ratings(local)
                n_lv = int(f.levels.max()) + 1
                elections.append(Election(dataset, spec.group, f, True, n_lv))
                continue
            try:
                f = read(local)
            except ValueError as exc:
                raise ValueError(f"cannot parse {local}: {exc}") from exc
            if f.data_type == "cat":
                if len(f.categories) < 3:
                    skipped.append(f"{dataset} {f.name}: {len(f.categories)} categories")
                    continue
                elections.append(Election(dataset, spec.group, f, True, len(f.categories)))
            else:
                elections.append(Election(dataset, spec.group, f, False, 0))
        print(f"  loaded {spec.series} {spec.ext}: {len(files)} files", flush=True)
    return elections, skipped


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def cutoffs(e: Election) -> range:
    return range(1, (e.n_levels if e.grades else e.file.levels.shape[1]))


def approval_matrix(e: Election, cutoff: int) -> np.ndarray:
    """Top ``cutoff`` grade levels, or the top ``cutoff`` indifference classes.

    For rankings, a candidate is approved if fewer than ``cutoff`` indifference
    classes are strictly above it and it is not in the voter's bottom class
    (the unranked candidates, or the last class of a complete order).
    """
    lv = e.file.levels
    if e.grades:
        return lv >= e.n_levels - cutoff
    # Each ballot's distinct levels, duplicates masked, so that counting the
    # levels above a candidate counts classes rather than candidates.
    srt = np.sort(lv, axis=1)
    distinct = np.where(np.diff(srt, axis=1, prepend=-np.inf) > 0, srt, -np.inf)
    above = (distinct[:, None, :] > lv[:, :, None]).sum(axis=2)
    return (above < cutoff) & (lv > lv.min(axis=1, keepdims=True))


def stage1(e: Election) -> dict[str, dict]:
    """Compute graph diagnostics from grouped ballots weighted by multiplicity."""
    lv, w = e.file.levels, e.file.counts
    pw, n_active = _build_pairwise_matrix(lv, w)
    out = {}
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(pw, n_active, kind)
        d = graph_diagnostics(beats)
        out[kind] = {
            "beats": beats,
            "n_active": int(n_active),
            "n_arcs": d.n_arcs,
            "cyclic": d.cyclic,
            "smith_size": len(d.smith),
            "smith_sc": d.smith_strongly_connected,
            "graph_bound": d.graph_bound,
        }
    return out


def stage2(e: Election, beats: np.ndarray) -> list[dict]:
    """Evaluate hypothetical common cutoffs; report PrefLib candidate IDs."""
    active = _non_abstaining_mask(e.file.levels)
    counts = e.file.counts[active]
    names = [str(j + 1) for j in range(e.file.levels.shape[1])]
    rows = []
    for c in cutoffs(e):
        appr = approval_matrix(e, c)[active]
        scores = _approval_scores(appr, counts)
        f = vulnerability_filter(beats, scores)
        rows.append({
            "cutoff": c,
            "approved_share": float(counts @ appr.sum(axis=1)
                                    / (counts.sum() * appr.shape[1])) if counts.sum() else 0.0,
            "winners": "; ".join(names[j] for j in f.winners),
            "winner_defeated": f.winner_defeated,
            "possibly_vulnerable": f.possibly_vulnerable,
            "witnesses": " | ".join(f"x={names[x]}, z={names[z]}, y={names[y]}"
                                    for x, z, y in f.witnesses),
        })
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

S1_FIELDS = ["group", "dataset", "file", "data_type", "n_voters", "n_candidates",
             "n_unique", "rule", "n_arcs", "cyclic", "smith_size", "smith_strongly_connected",
             "graph_bound"]
S2_FIELDS = ["group", "dataset", "file", "rule", "cutoff", "approved_share",
             "winners", "winner_defeated", "possibly_vulnerable", "witnesses"]
MANIFEST_FIELDS = ["path", "preflib_commit", "n_voters", "n_active"]


GROUPS = ("political election", "organisational election", "political poll")


def group_statistics(s1: list[dict]):
    """Yield one aggregate for each group (and the total), by majority relation."""
    for group in (*GROUPS, None):
        rows = [r for r in s1 if group is None or r["group"] == group]
        for rule in RULE.values():
            rs = [r for r in rows if r["rule"] == rule]
            ms = [r["n_candidates"] for r in rs]
            density = np.mean([r["n_arcs"] / (r["n_candidates"] * (r["n_candidates"] - 1) / 2)
                               for r in rs])
            yield (group, rule, len(rs), sum(r["n_voters"] for r in rs), min(ms), max(ms), density,
                   sum(r["cyclic"] for r in rs), sum(not r["smith_strongly_connected"] for r in rs),
                   sum(r["smith_size"] == 1 for r in rs), sum(r["graph_bound"] for r in rs))


def group_table(s1: list[dict]) -> list[str]:
    """Markdown table of group-level graph diagnostics."""
    lines = ["| Group | Files | Ballots | m | Rule | Arc density | Cyclic | Smith not s.c. | "
             "Condorcet winner | Graph bound |", "|" + "---|" * 10]
    for group, rule, count, ballots, lo, hi, density, cyclic, not_sc, cw, bound in group_statistics(s1):
        label = "**Total**" if group is None else group
        head = (f"| {label} | {count} | {ballots:,} | {lo}–{hi} "
                if rule == RULE["absolute"] else "| | | | ")
        lines.append(head + f"| {rule} | {density:.2f} | {cyclic} | {not_sc} | {cw} | {bound} |")
    return lines


def write_markdown(path: str, s1: list[dict], s2: list[dict], skipped: list[str],
                   approval_cutoffs: bool) -> None:
    agg: dict[tuple, dict] = defaultdict(lambda: defaultdict(int))
    for r in s1:
        a = agg[(r["group"], r["dataset"], r["rule"])]
        a["files"] += 1
        a["voters"] += r["n_voters"]
        a["cyclic"] += r["cyclic"]
        a["not_sc"] += not r["smith_strongly_connected"]
        a["bound"] += r["graph_bound"]
    lines = ["# Rank-monotonicity check of AV-MR on PrefLib elections and political polls", "",
             "## Stage 1: graph bound (no approvals)", "",
             "| Group | Dataset | Rule | Files | Voters | Cyclic | Smith not s.c. | "
             "Graph bound |", "|" + "---|" * 8]
    for (g, d, rule), a in agg.items():
        lines.append(f"| {g} | {d} | {rule} | {a['files']} | {a['voters']:,} | {a['cyclic']} | "
                     f"{a['not_sc']} | **{a['bound']}** |" if a["bound"] else
                     f"| {g} | {d} | {rule} | {a['files']} | {a['voters']:,} | {a['cyclic']} | "
                     f"{a['not_sc']} | 0 |")
    for rule in RULE.values():
        rs = [r for r in s1 if r["rule"] == rule]
        lines.append("")
        lines.append(f"- {rule}: {sum(r['graph_bound'] for r in rs)} of {len(rs)} files pass "
                     f"the graph bound; {sum(r['cyclic'] for r in rs)} have a majority cycle; "
                     f"{sum(not r['smith_strongly_connected'] for r in rs)} have a Smith set "
                     "that is not strongly connected.")
    lines += ["", "### By group", "", *group_table(s1)]

    passing = [r for r in s1 if r["graph_bound"]]
    if passing:
        lines += ["", "### Files passing the graph bound", "",
                  "| Rule | Dataset | File | Voters | m | Arcs | Smith size |",
                  "|" + "---|" * 7]
        for r in passing:
            lines.append(f"| {r['rule']} | {r['dataset']} | {r['file']} | "
                         f"{r['n_voters']:,} | {r['n_candidates']} | {r['n_arcs']} | "
                         f"{r['smith_size']} |")
    if passing and approval_cutoffs:
        lines += ["", "## Stage 2: Approval-dependent filter at hypothetical cutoffs", ""]
        by_file: dict[tuple, list[dict]] = defaultdict(list)
        for r in s2:
            by_file[(r["rule"], r["dataset"], r["file"])].append(r)
        for (rule, d, f), rs in by_file.items():
            hits = [r for r in rs if r["possibly_vulnerable"]]
            lines.append(f"- {rule}, {d} {f}: {len(hits)} of {len(rs)} cutoffs pass"
                         + (": " + "; ".join(f"cutoff {r['cutoff']} (winner {r['winners']}; "
                                             f"{r['witnesses']})" for r in hits) if hits else "."))
    elif not passing:
        lines += ["", "No file passes the graph condition. No approval cutoffs were evaluated."]
    else:
        lines += ["", "No approval cutoffs were evaluated (graph-only run)."]
    if skipped:
        lines += ["", "## Skipped (fewer than 3 categories: approval ballots)", ""]
        lines += [f"- {s}" for s in skipped]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache", default="data/preflib", help="download cache directory")
    p.add_argument("-o", "--output", default="output/preflib_rank_monotonicity",
                    help="output prefix (_stage1.csv, _stage2.csv, _manifest.csv, .md)")
    p.add_argument("--approval-cutoffs", action="store_true",
                   help="test hypothetical cutoffs on profiles that pass the graph condition")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    start = time.monotonic()
    elections, skipped = load_elections(Path(args.cache))
    print(f"{len(elections)} elections loaded ({time.monotonic() - start:.0f}s)", flush=True)

    s1, s2, manifest = [], [], []
    for i, e in enumerate(elections, 1):
        f = e.file
        res = stage1(e)
        manifest.append({"path": f"datasets/{e.dataset}/{f.name}", "preflib_commit": PREFLIB_COMMIT,
                         "n_voters": f.n_voters, "n_active": res["absolute"]["n_active"]})
        for kind, r in res.items():
            base = {"group": e.group, "dataset": e.dataset, "file": f.name}
            s1.append({**base, "data_type": f.data_type, "n_voters": f.n_voters,
                       "n_candidates": f.levels.shape[1], "n_unique": len(f.counts),
                       "rule": RULE[kind], "n_arcs": r["n_arcs"], "cyclic": r["cyclic"],
                       "smith_size": r["smith_size"], "smith_strongly_connected": r["smith_sc"],
                       "graph_bound": r["graph_bound"]})
            if args.approval_cutoffs and r["graph_bound"]:
                s2 += [{**base, "rule": RULE[kind], **row} for row in stage2(e, r["beats"])]
        if i % 100 == 0:
            print(f"  {i}/{len(elections)} ({time.monotonic() - start:.0f}s)", flush=True)

    for name, rows, fields in (("_stage1.csv", s1, S1_FIELDS), ("_stage2.csv", s2, S2_FIELDS),
                               ("_manifest.csv", manifest, MANIFEST_FIELDS)):
        with open(args.output + name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    write_markdown(args.output + ".md", s1, s2, skipped, args.approval_cutoffs)

    for rule in RULE.values():
        rs = [r for r in s1 if r["rule"] == rule]
        hits = [r for r in s2 if r["rule"] == rule and r["possibly_vulnerable"]]
        print(f"{rule}: graph condition in {sum(r['graph_bound'] for r in rs)} of {len(rs)} files"
              + (f"; filter passes in {len(hits)} (file, cutoff) pairs"
                 if args.approval_cutoffs else ""))
    print(f"Written {args.output}_stage1.csv, {args.output}_stage2.csv, "
          f"{args.output}_manifest.csv, {args.output}.md "
          f"({time.monotonic() - start:.0f}s)")


if __name__ == "__main__":
    main()
