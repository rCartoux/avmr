"""Summarize synthetic experiment archives and PrefLib graph diagnostics.

Reads ``output/synthetic/experiments_*.npz`` and writes

* ``output/synthetic/summary.md``: rank monotonicity (synthetic and PrefLib),
  winner-set agreement, approval ties and final outcome multiplicity,
  acyclic defeat, and the κ sweep diagnostics;
* ``output/synthetic/diagnostic_tables.md``: condensed graph and winner diagnostics;
* ``output/synthetic/figures/``:
  - ``winner_agreement_n<n>``: exact equality of sets of possible winners, AV–MR variants
    against AV and against the Smith-set rules, against the approved share;
  - ``winner_agreement_kappa_n1000``: the same against the Dirichlet κ of the
    bloc cultures, τ = 1/m;
  - ``figure_rank_bars``: graph condition and filter at τ = 1/m,
    per culture and electorate size;
  - ``figure_filter_tau``: filter against the calibrated approval share;
  - ``figure_filter_kappa``: graph condition and filter against κ.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

CULTURE_LABEL = {"ic": "IC (strict)", "strict_blocs": "Strict blocs", "iwo": "IWO",
                 "iwo_blocs": "IWO blocs"}
CULTURE_ORDER = ("ic", "strict_blocs", "iwo", "iwo_blocs")
RULE_LABEL = {"AV": "AV", "AVMR-abs": "AV–MR", "AVMR-rel": "AV–MR_R",
              "Smith-AV": "Majority-approval_M", "Maj-AV": "Majority-approval_R", "MAVR": "MAVR",
              "PAVR": "PAVR", "CCAVR": "CCAVR", "S-PAVR": "S-PAVR", "S-CCAVR": "S-CCAVR",
              "S-PhrR": "S-PhrR", "SAVR": "SAVR", "EnePhrR-Droop": "EnePhrR-Droop",
              "EnePhrR-Hare": "EnePhrR-Hare"}
AVR_FAMILY = ("PAVR", "CCAVR", "S-PAVR", "S-CCAVR", "S-PhrR", "SAVR", "EnePhrR-Droop",
              "EnePhrR-Hare")
SUMMARY_FIELDS = ("culture", "sweep", "n_voters", "strict", "n_candidates", "n_blocs",
                  "rules", "kinds", "alphas", "target_share", "approved_share", "winners",
                  "missing", "exact_ties", "cyclic", "smith_sc", "graph_bound", "filter",
                  "defeated_mask", "acyclic_defeated_mask")


@dataclass
class Run:
    data: dict
    culture: str
    sweep: str
    n: int
    strict: bool

    @property
    def label(self) -> str:
        return f"{CULTURE_LABEL[self.culture]}, n = {self.n:,}"

    @property
    def rules(self) -> list[str]:
        return list(self.data["rules"])

    def r(self, name: str) -> int:
        return self.rules.index(name)


def load_runs(pattern: str) -> list[Run]:
    runs = []
    for path in sorted(glob.glob(pattern)):
        with np.load(path, allow_pickle=False) as archive:
            d = {key: archive[key] for key in SUMMARY_FIELDS}
            if "largest_bloc" in archive:
                d["largest_bloc"] = archive["largest_bloc"]
        runs.append(Run(d, str(d["culture"]), str(d["sweep"]), int(d["n_voters"]),
                        bool(d["strict"])))
    key = {c: i for i, c in enumerate(CULTURE_ORDER)}
    return sorted(runs, key=lambda r: (r.sweep, r.n, key[r.culture]))


# ---------------------------------------------------------------------------
# Derived quantities
# ---------------------------------------------------------------------------


def membership(masks: np.ndarray, m: int) -> np.ndarray:
    """Bitmasks (...) -> boolean membership (..., m)."""
    return ((masks[..., None].astype(np.int64) >> np.arange(m)) & 1).astype(bool)


def equal_share(run: Run, a: str, b: str) -> np.ndarray:
    """(P, T) share of elections with exactly equal sets of possible winners."""
    w = run.data["winners"]                                           # (P, E, T, R)
    return (w[..., run.r(a)] == w[..., run.r(b)]).mean(axis=1)


def multiple_share(run: Run, name: str) -> np.ndarray:
    """(P, T) share of elections where the rule has more than one possible winner."""
    w = run.data["winners"][..., run.r(name)]
    return ((w & (w - 1)) != 0).mean(axis=1)


def check_strict_identities(run: Run) -> None:
    """Under strict rankings, AV–MR = AV–MR_R and majority-approval_M = majority-approval_R;
    the merged curves and panels rely on it."""
    if run.strict:
        for a, b in (("AVMR-abs", "AVMR-rel"), ("Smith-AV", "Maj-AV")):
            if equal_share(run, a, b).min() < 1:
                raise SystemExit(f"{run.label}: {a} and {b} differ under strict rankings")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def share_ci(flags: np.ndarray) -> str:
    k, n = int(flags.sum()), flags.size
    lo, hi = wilson(k, n)
    return f"{pct(k / n, 2)} [{pct(lo, 2)}, {pct(hi, 2)}]"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def table_t1(runs: list[Run]) -> list[str]:
    lines = ["| Culture | n | Relation | Missing arcs | Exact ties | Cyclic | S not s.c. | "
             "Cyclic and not s.c. | Graph bound | Filter, τ = 1/m | Filter, some τ | "
             "AV winner defeated, τ = 1/m |", "|" + "---|" * 12]
    for run in runs:
        d = run.data
        m = int(d["n_candidates"])
        av = membership(d["winners"][0, :, -1, run.r("AV")], m)       # (E, m)
        for k, kind in enumerate(d["kinds"]):
            if run.strict and k == 1:
                continue
            relation = "≻_M = ≻_R" if run.strict else ("≻_M" if kind == "absolute" else "≻_R")
            defeated = membership(d["defeated_mask"][0, :, k], m)
            av_defeated = (av & defeated).any(axis=1)
            lines.append(
                f"| {CULTURE_LABEL[run.culture]} | {run.n:,} | {relation} | "
                f"{d['missing'][0, :, k].mean():.2f} | {d['exact_ties'][0].mean():.2f} | "
                f"{pct(d['cyclic'][0, :, k].mean())} | {pct(1 - d['smith_sc'][0, :, k].mean())} | "
                f"{pct((d['cyclic'][0, :, k] & ~d['smith_sc'][0, :, k]).mean(), 2)} | "
                f"{share_ci(d['graph_bound'][0, :, k])} | {share_ci(d['filter'][0, :, -1, k])} | "
                f"{share_ci(d['filter'][0, :, :, k].any(axis=1))} | {pct(av_defeated.mean())} |")
    return lines


def table_t4(runs: list[Run]) -> list[str]:
    head = [RULE_LABEL[r] for r in runs[0].rules]
    lines = ["Share of elections at τ = 1/m where some possible winner is acyclically defeated "
             "(defeated and on no cycle) for ≻_M / ≻_R.", "",
             "| Culture | n | " + " | ".join(head) + " |", "|" + "---|" * (2 + len(head))]
    for run in runs:
        d = run.data
        m = int(d["n_candidates"])
        member = membership(d["winners"][0, :, -1, :], m)              # (E, R, m)
        cells = []
        for j in range(len(run.rules)):
            vals = []
            for k in range(2):
                acyclic = membership(d["acyclic_defeated_mask"][0, :, k], m)
                vals.append(pct((member[:, j] & acyclic).any(axis=1).mean()))
            cells.append(vals[0] if run.strict else f"{vals[0]} / {vals[1]}")
        lines.append(f"| {CULTURE_LABEL[run.culture]} | {run.n:,} | " + " | ".join(cells) + " |")
    return lines


WINNER_PAIRS = [("AVMR-abs", "AV"), ("AVMR-rel", "AV"), ("AVMR-abs", "Smith-AV"),
                ("AVMR-rel", "Maj-AV")]


def table_winner_agreement(runs: list[Run]) -> list[str]:
    """Share of exactly equal possible-winner sets at τ = 1/m, with the grid range."""
    head = [f"{RULE_LABEL[a]} = {RULE_LABEL[b]}" for a, b in WINNER_PAIRS]
    lines = ["Equality means exactly the same set of possible winners, without comparing "
             "winner probabilities. Shares at τ = 1/m; in parentheses, the range over "
             "the calibrated grid. Under strict rankings, AV–MR = AV–MR_R and "
             "majority-approval_M = majority-approval_R.", "",
             "| Culture | n | " + " | ".join(head) + " |", "|" + "---|" * (2 + len(head))]
    for run in runs:
        cells = []
        for a, b in WINNER_PAIRS:
            s = equal_share(run, a, b)[0]
            cells.append(f"{pct(s[-1])} ({pct(s[:-1].min())}–{pct(s[:-1].max())})")
        lines.append(f"| {CULTURE_LABEL[run.culture]} | {run.n:,} | " + " | ".join(cells) + " |")
    return lines


def table_approval_ties(runs: list[Run]) -> list[str]:
    lines = ["Share of elections with a tie for highest approval score (AV), compared with "
             "the shares with multiple possible final winners for the two AV–MR variants. "
             "Values at τ = 1/m; in parentheses, the range over the calibrated grid.", "",
             "| Culture | n | AV tie for first | AV–MR multiple winners | AV–MR_R multiple winners |",
             "|---|---|---|---|---|"]
    for run in runs:
        cells = []
        for name in ("AV", "AVMR-abs", "AVMR-rel"):
            s = multiple_share(run, name)[0]
            cells.append(f"{pct(s[-1])} ({pct(s[:-1].min())}–{pct(s[:-1].max())})")
        lines.append(f"| {CULTURE_LABEL[run.culture]} | {run.n:,} | " + " | ".join(cells) + " |")
    return lines


# ---------------------------------------------------------------------------
# Compact rank-monotonicity and acyclic-defeat diagnostics
# ---------------------------------------------------------------------------


def _find(runs: list[Run], culture: str, n: int) -> Run | None:
    return next((r for r in runs if r.culture == culture and r.n == n and r.sweep == "tau"),
                None)


def compact_rank_rows(runs: list[Run], n: int):
    """Rank diagnostics with the shared manuscript/summary rounding conventions."""
    for culture in CULTURE_ORDER:
        run = _find(runs, culture, n)
        if run is None:
            continue
        d = run.data
        m = int(d["n_candidates"])
        for k in range(2):
            if run.strict and k == 1:
                continue
            rel = (r"\succ_M=\succ_R" if run.strict else
                   (r"\succ_M" if k == 0 else r"\succ_R"))
            # Arc density: share of the m(m-1)/2 pairs joined by an arc.
            density = 1 - d["missing"][0, :, k].mean() / (m * (m - 1) / 2)
            bound, filt = d["graph_bound"][0, :, k].mean(), d["filter"][0, :, -1, k].mean()
            # Exact zeros are printed as 0, rounded ones keep their digits.
            cells = ["0" if density == 0 else f"{density:.3f}",
                     pct(d["cyclic"][0, :, k].mean()),
                     pct(1 - d["smith_sc"][0, :, k].mean()),
                     "0" if bound == 0 else pct(bound, 2),
                     "0" if filt == 0 else pct(filt, 2)]
            yield culture, rel, cells


def compact_rank_table(runs: list[Run], n: int) -> list[str]:
    """Rank-monotonicity diagnostics for one electorate size."""
    lines = ["| Culture | Relation | Arc density | Cyclic | $S$ not s.c. | Graph condition | "
             "Filter, $\\tau=1/m$ |", "|" + "---|" * 7]
    for culture, rel, cells in compact_rank_rows(runs, n):
        lines.append(f"| {CULTURE_LABEL[culture]} | ${rel}$ | " + " | ".join(cells) + " |")
    return lines


PAPER_DEFEAT_RULES = ("AV", "AVMR-abs", "AVMR-rel", "Smith-AV", "Maj-AV", "MAVR")


def acyclic_defeat_rows(runs: list[Run], n: int):
    """Rules in paper order and extremes across the AVR family, by relation."""
    for culture in CULTURE_ORDER:
        run = _find(runs, culture, n)
        if run is None:
            continue
        d = run.data
        m = int(d["n_candidates"])
        member = membership(d["winners"][0, :, -1, :], m)
        acyc = [membership(d["acyclic_defeated_mask"][0, :, k], m) for k in range(2)]
        share = np.array([[(member[:, j] & acyc[k]).any(axis=1).mean() for k in range(2)]
                          for j in range(len(run.rules))])                  # (R, 2)
        fam = share[[run.r(x) for x in AVR_FAMILY]]
        yield run, share[[run.r(x) for x in PAPER_DEFEAT_RULES]], fam.min(axis=0), fam.max(axis=0)


def compact_acyclic_table(runs: list[Run], n: int = 1000) -> list[str]:
    """Possible winners acyclically defeated at τ = 1/m (≻_M / ≻_R)."""
    head = [RULE_LABEL[x] for x in PAPER_DEFEAT_RULES] + ["AVR family (range)"]
    lines = ["| Culture | " + " | ".join(head) + " |", "|" + "---|" * (1 + len(head))]
    for run, shares, lo, hi in acyclic_defeat_rows(runs, n):

        def fmt(vals):
            return pct(vals[0]) if run.strict else f"{pct(vals[0])} / {pct(vals[1])}"

        cells = [fmt(vals) for vals in shares]
        cells.append(f"{pct(lo[0])}–{pct(hi[0])}" if run.strict else
                     f"{pct(lo[0])}–{pct(hi[0])} / {pct(lo[1])}–{pct(hi[1])}")
        lines.append(f"| {CULTURE_LABEL[run.culture]} | " + " | ".join(cells) + " |")
    return lines


def table_kappa(runs: list[Run]) -> list[str]:
    """κ sweep at τ = 1/m: graph diagnostics and winner-set agreement."""
    lines = []
    for run in (r for r in runs if r.sweep == "alpha"):
        d = run.data
        m = int(d["n_candidates"])
        w = d["winners"][:, :, 0]                                     # (P, E, R)
        shares = [equal_share(run, x, y)[:, 0] for x, y in WINNER_PAIRS]
        lines += [f"### {CULTURE_LABEL[run.culture]}, n = {run.n:,}, τ = 1/m, "
                  f"{w.shape[1]:,} profiles per κ", "",
                  "Graph diagnostics per relation (≻_M / ≻_R): arc density, cyclic, S not "
                   "strongly connected, graph condition, filter. The agreement columns count "
                   "exact equality of possible-winner sets, without comparing probabilities: "
                   "AV–MR = AV, AV–MR_R = AV, AV–MR = majority-approval_M, "
                    "AV–MR_R = majority-approval_R. Largest-bloc statistics use the rounded "
                    "sizes in the simulated profiles and are unavailable for older archives.", "",
                  "| κ | approved | arc density | cyclic | S not s.c. | graph cond. | filter | "
                   "MR = AV | MR_R = AV | MR = MA_M | MR_R = MA_R | mean largest bloc | "
                   "largest bloc > n/2 |", "|" + "---|" * 13]
        for p, a in enumerate(d["alphas"]):
            def both(f):
                return " / ".join(f(k) for k in range(2))
            dens = both(lambda k: f"{1 - d['missing'][p, :, k].mean() / (m * (m - 1) / 2):.3f}")
            cyc = both(lambda k: pct(d["cyclic"][p, :, k].mean()))
            nsc = both(lambda k: pct(1 - d["smith_sc"][p, :, k].mean()))
            gb = both(lambda k: pct(d["graph_bound"][p, :, k].mean(), 2))
            fl = both(lambda k: pct(d["filter"][p, :, 0, k].mean(), 2))
            same = [pct(s[p]) for s in shares]
            bloc_stats = "— | —"
            if "largest_bloc" in d:
                shares_largest = d["largest_bloc"][p] / run.n
                bloc_stats = f"{pct(shares_largest.mean())} | {pct((shares_largest > 0.5).mean())}"
            lines.append(f"| {a:g} | {pct(d['approved_share'][p, :, 0].mean())} | {dens} | {cyc} "
                         f"| {nsc} | {gb} | {fl} | " + " | ".join(same)
                         + f" | {bloc_stats} |")
        lines += [""]
    return lines


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _kappa_runs(runs: list[Run]) -> list[Run]:
    key = {c: i for i, c in enumerate(CULTURE_ORDER)}
    return sorted((r for r in runs if r.sweep == "alpha"), key=lambda r: key[r.culture])


def _kappa_axis(ax) -> None:
    ax.set_xscale("log")
    ax.axvline(1, color="grey", ls=":", lw=1)                         # κ of the τ runs
    ax.set_xlabel("Dirichlet κ (log scale)")
    ax.grid(True, ls=":", alpha=0.5)


def plot_filter_kappa(runs: list[Run], path: str) -> None:
    """Graph condition (solid) and filter at τ = 1/m (dashed) against
    the Dirichlet κ of the bloc cultures. Same split as the τ figure: (a) IWO blocs
    under ≻_M, (b) strict blocs and IWO blocs under ≻_R."""
    by_culture = {r.culture: r for r in _kappa_runs(runs)}
    panels = [("(a) IWO blocs, $\\succ_M$", [("iwo_blocs", 0)]),
              ("(b) Strict blocs and IWO blocs, $\\succ_R$",
               [("strict_blocs", 0), ("iwo_blocs", 1)])]
    if not by_culture:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), squeeze=False)
    for ax, (title, series) in zip(axes[0], panels):
        handles = []
        for culture, k in series:
            run = by_culture.get(culture)
            if run is None:
                continue
            color, label = FILTER_STYLES[(culture, k)]
            a, d = run.data["alphas"], run.data
            ax.plot(a, 100 * d["graph_bound"][:, :, k].mean(1), color=color, lw=1.5,
                    marker="o", ms=3)
            ax.plot(a, 100 * d["filter"][:, :, 0, k].mean(1), color=color, lw=1.5, ls="--",
                    marker="o", ms=3)
            if len(series) > 1:
                handles.append(Line2D([], [], color=color, lw=1.5, label=label))
        handles += [Line2D([], [], color="grey", lw=1.5, label="graph condition"),
                    Line2D([], [], color="grey", lw=1.5, ls="--",
                           label="filter, $\\tau=1/m$")]
        _kappa_axis(ax)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(bottom=0)
        ax.legend(handles=handles, fontsize=8, loc="upper left")
    axes[0, 0].set_ylabel("% of profiles")
    fig.tight_layout()
    _save(fig, path)


def plot_winner_agreement_kappa(runs: list[Run], path: str) -> None:
    """Share of identical winner sets against the Dirichlet κ, τ = 1/m;
    same panels and styles as the τ figure."""
    kruns = _kappa_runs(runs)
    if not kruns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), squeeze=False)
    for ax, (title, series) in zip(axes[0], WINNER_PANELS):
        for run in kruns:
            for subject, other, ls in series:
                if run.strict and subject == "AVMR-rel":
                    continue
                y = 100 * equal_share(run, subject, other)[:, 0]
                ax.plot(run.data["alphas"], y, color=CULTURE_COLOR[run.culture], ls=ls, lw=1.7,
                        marker="o", ms=3)
        _kappa_axis(ax)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(top=100.5)
    axes[0, 0].set_ylabel("% of elections with identical sets\nof possible winners")
    handles = []
    for run in kruns:
        label = CULTURE_LABEL[run.culture]
        if run.strict:
            label += " (strict: one curve, variants coincide)"
        handles.append(Line2D([], [], color=CULTURE_COLOR[run.culture], lw=1.7, label=label))
    handles += [Line2D([], [], color="grey", lw=1.7, label="AV–MR"),
                Line2D([], [], color="grey", lw=1.7, ls="--", label="AV–MR$_R$")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Winner-set agreement, bloc cultures, n = {kruns[0].n:,}, τ = 1/m", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


FILTER_STYLES = {("iwo_blocs", 0): ("#d62728", "IWO blocs, $\\succ_M$"),
                 ("ic", 0): ("#1f77b4", "IC ($\\succ_M=\\succ_R$)"),
                 ("strict_blocs", 0): ("#ff7f0e", "Strict blocs ($\\succ_M=\\succ_R$)"),
                 ("iwo", 1): ("#2ca02c", "IWO, $\\succ_R$"),
                 ("iwo_blocs", 1): ("#9467bd", "IWO blocs, $\\succ_R$")}


# Groups of the bar chart: (culture, relation index, label), per panel.
# IWO under ≻_M is left out: no profile satisfies the graph condition.
RANK_BAR_PANELS = [
    ("(a) IC, strict blocs, and IWO and IWO blocs under $\\succ_R$",
     [("ic", 0, "IC"), ("strict_blocs", 0, "Strict blocs"), ("iwo", 1, "IWO, $\\succ_R$"),
      ("iwo_blocs", 1, "IWO blocs, $\\succ_R$")]),
    ("(b) IWO blocs under $\\succ_M$", [("iwo_blocs", 0, "IWO blocs, $\\succ_M$")]),
]
RANK_BAR_GAP = 0.6                                                    # between groups


def _rank_bar_panel(ax, runs: list[Run], groups: list, sizes: tuple[int, ...]) -> None:
    """One panel: a light bar (graph condition) and a dark bar
    in front of it (filter at τ = 1/m) per electorate size, grouped by culture."""
    bars = []                                                         # (x, color, bound, filter)
    ticks, tick_labels, centres, x = [], [], [], 0.0
    for culture, k, label in groups:
        xs = []
        for n in sizes:
            run = _find(runs, culture, n)
            if run is None:
                continue
            d = run.data
            bars.append((x, FILTER_STYLES[(culture, k)][0],
                         100 * d["graph_bound"][0, :, k].mean(),
                         100 * d["filter"][0, :, -1, k].mean()))
            xs.append(x)
            ticks.append(x)
            tick_labels.append(f"$n={n:,}$".replace(",", "{,}"))
            x += 1
        if xs:
            centres.append((float(np.mean(xs)), label))
        x += RANK_BAR_GAP
    if not bars:
        ax.axis("off")
        return
    top = 1.2 * (max(b[2] for b in bars) or 1)
    line = 0.055 * top                                                # height of a label
    for x, color, bound, filt in bars:
        ax.bar(x, bound, width=0.8, color=color, alpha=0.35, edgecolor=color, lw=0.8)
        ax.bar(x, filt, width=0.8, color=color)

        def label(y, v, **kw):
            ax.text(x, y, "0" if v == 0 else f"{v:.2f}%", ha="center", va="bottom",
                    fontsize=7, **kw)

        # Filter label just above the dark bar, inside the light one when there is room;
        # otherwise just above the light bar, with the graph-condition label lifted above it,
        # so that the graph-condition value is always the upper one.
        room = bound - filt >= 1.3 * line
        label(filt + 0.01 * top if room else bound + 0.01 * top, filt, color=color,
              fontweight="bold")
        label(bound + 0.01 * top + (0 if room else line), bound)
    ax.set_ylim(0, top)
    ax.set_xlim(ticks[0] - 0.7, ticks[-1] + 0.7)
    ax.set_xticks(ticks, tick_labels, fontsize=8)
    groups_axis = ax.secondary_xaxis("bottom")
    groups_axis.set_xticks([c for c, _ in centres], [lab for _, lab in centres], fontsize=9)
    groups_axis.tick_params(length=0, pad=20)
    groups_axis.spines["bottom"].set_visible(False)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.set_ylabel("% of profiles")
    ax.grid(True, axis="y", ls=":", alpha=0.5)
    ax.set_axisbelow(True)


def plot_rank_bars(runs: list[Run], path: str, sizes: tuple[int, ...] = (1000, 10000)) -> None:
    """Share of profiles satisfying the graph condition (light bars)
    and passing the filter at τ = 1/m (dark bars, a subset), per culture, relation and
    electorate size. (a) the settings with low shares, (b) IWO blocs under ≻_M, on its own
    scale. Both panels use the same width per bar, and the legend fills the space next
    to (b)."""
    span = [len(g) * len(sizes) + (len(g) - 1) * RANK_BAR_GAP + 0.4 for _, g in RANK_BAR_PANELS]
    fig = plt.figure(figsize=(10, 7))
    gs = fig.add_gridspec(2, 2, width_ratios=[span[1], span[0] - span[1]])
    axes = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0])]
    for ax, (title, groups) in zip(axes, RANK_BAR_PANELS):
        _rank_bar_panel(ax, runs, groups, sizes)
        ax.set_title(title, fontsize=10, loc="left")
    legend_ax = fig.add_subplot(gs[1, 1])
    legend_ax.axis("off")
    legend_ax.legend(handles=[Patch(color="grey", alpha=0.35,
                                    label="graph condition (Proposition 9)"),
                               Patch(color="grey", label="filter, $\\tau=1/m$ (Proposition 8)")],
                     loc="center", fontsize=9, frameon=False)
    fig.tight_layout()
    _save(fig, path)


def plot_filter_tau(runs: list[Run], path: str, sizes: tuple[int, ...] = (1000, 10000)) -> None:
    """Share of profiles passing the approval-dependent filter against
    the approved share targeted by the τ calibration.

    (a) IWO blocs under ≻_M, whose shares are an order of magnitude higher;
    (b) the other cultures and relations. IWO under ≻_M is left out (no profile
    passes). Solid: n = 1,000; dashed: n = 10,000. The 20 calibrated τ sit at
    their target shares; τ = 1/m, which has no target, sits at its measured
    mean approved share (about 50%). The dotted guide marks that value
    for the last series drawn in each panel."""
    panels = [("(a) IWO blocs, $\\succ_M$", [("iwo_blocs", 0)]),
              ("(b) Other cultures (IWO, $\\succ_M$: always 0)",
               [("ic", 0), ("strict_blocs", 0), ("iwo", 1), ("iwo_blocs", 1)])]
    line_styles = dict(zip(sizes, ("-", "--", ":")))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), squeeze=False)
    for ax, (title, series) in zip(axes[0], panels):
        handles = []
        fixed_share = None
        for culture, k in series:
            color, label = FILTER_STYLES[(culture, k)]
            drawn = False
            for n in sizes:
                run = _find(runs, culture, n)
                if run is None:
                    continue
                target = run.data["target_share"].astype(float)
                measured = run.data["approved_share"][0].mean(axis=0)
                x = 100 * np.where(np.isnan(target), measured, target)
                fixed_share = x[-1]                                  # τ = 1/m
                y = 100 * run.data["filter"][0, :, :, k].mean(axis=0)
                order = np.argsort(x)
                ax.plot(x[order], y[order], color=color, ls=line_styles[n], lw=1.5,
                        marker="o", ms=3)
                drawn = True
            if drawn and len(series) > 1:
                handles.append(Line2D([], [], color=color, lw=1.5, label=label))
        handles += [Line2D([], [], color="grey", ls=line_styles[n], lw=1.5,
                           label=f"$n={n:,}$".replace(",", "{,}")) for n in sizes]
        if fixed_share is not None:
            ax.axvline(fixed_share, color="grey", ls=":", lw=1)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("approved candidates (%), calibration target")
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend(handles=handles, fontsize=8, loc="upper center")
    axes[0, 0].set_ylabel("% of profiles passing the filter")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save(fig, path: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _tau_axis(run: Run) -> tuple[np.ndarray, np.ndarray]:
    """Mean approved share (%) of the calibrated τ (τ = 1/m left out), and their order."""
    x = 100 * run.data["approved_share"][0].mean(axis=0)              # (T,)
    grid = np.arange(len(x) - 1)
    return x, grid[np.argsort(x[grid])]


CULTURE_COLOR = {"ic": "#1f77b4", "strict_blocs": "#ff7f0e", "iwo": "#2ca02c",
                 "iwo_blocs": "#d62728"}
WINNER_PANELS = [
    ("(a) AV–MR = AV (solid), AV–MR$_R$ = AV (dashed)",
     [("AVMR-abs", "AV", "-"), ("AVMR-rel", "AV", "--")]),
    ("(b) AV–MR = majority-approval$_M$ (solid),\nAV–MR$_R$ = majority-approval$_R$ (dashed)",
     [("AVMR-abs", "Smith-AV", "-"), ("AVMR-rel", "Maj-AV", "--")]),
]


def plot_winner_agreement(runs: list[Run], path: str) -> None:
    """Share of identical winner sets against the approved share, one curve per
    culture and AV–MR variant (one curve under strict rankings)."""
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), squeeze=False)
    for ax, (title, series) in zip(axes[0], WINNER_PANELS):
        for run in runs:
            x, order = _tau_axis(run)
            for subject, other, ls in series:
                if run.strict and subject == "AVMR-rel":
                    continue                                          # same curve as AV–MR
                y = 100 * equal_share(run, subject, other)[0]
                ax.plot(x[order], y[order], color=CULTURE_COLOR[run.culture], ls=ls, lw=1.7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("mean approved share (%)")
        ax.set_ylim(top=100.5)
        ax.grid(True, ls=":", alpha=0.5)
    axes[0, 0].set_ylabel("% of elections with identical sets\nof possible winners")
    handles = []
    for run in runs:
        label = CULTURE_LABEL[run.culture].replace(" (strict)", "")
        if run.strict:
            label += " (strict: one curve, variants coincide)"
        handles.append(Line2D([], [], color=CULTURE_COLOR[run.culture], lw=1.7, label=label))
    handles += [Line2D([], [], color="grey", lw=1.7, label="AV–MR"),
                Line2D([], [], color="grey", lw=1.7, ls="--", label="AV–MR$_R$")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(f"Winner-set agreement, n = {runs[0].n:,}", fontsize=10)
    fig.tight_layout()
    _save(fig, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def load_stage1(stage1_csv) -> list[dict]:
    with open(stage1_csv, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for key in ("n_voters", "n_candidates", "n_arcs", "smith_size"):
            r[key] = int(r[key])
        for key in ("cyclic", "smith_strongly_connected", "graph_bound"):
            r[key] = {"True": True, "False": False}[r[key]]
    return rows


def preflib_table(stage1_csv: str) -> list[str]:
    if not os.path.exists(stage1_csv):
        return [f"({stage1_csv} not found; run run_preflib_rank_monotonicity.py.)"]
    from run_preflib_rank_monotonicity import group_table

    return group_table(load_stage1(stage1_csv))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", default="output/synthetic/experiments_*.npz")
    p.add_argument("--out-dir", default="output/synthetic")
    p.add_argument("--preflib", default="output/preflib_rank_monotonicity_stage1.csv")
    args = p.parse_args()
    runs = load_runs(args.input)
    if not runs:
        raise SystemExit(f"no file matches {args.input}")
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    tau_runs = [r for r in runs if r.sweep == "tau"]
    alpha_runs = [r for r in runs if r.sweep == "alpha"]
    lines = ["# Simulation results", "",
             "Runs: " + ", ".join(f"{r.label} ({r.sweep})" for r in runs) + ".", ""]
    if tau_runs:
        r0 = tau_runs[0].data
        lines += [f"m = {int(r0['n_candidates'])}; profiles per run: "
                  + ", ".join(f"{r.label}: {r.data['winners'].shape[1]:,}" for r in tau_runs)
                  + ".", ""]
        lines += ["## Approval shares", "", "| Culture | n | τ = 1/m | grid min | grid max |",
                  "|---|---|---|---|---|"]
        for r in tau_runs:
            a = r.data["approved_share"][0].mean(axis=0)
            lines.append(f"| {CULTURE_LABEL[r.culture]} | {r.n:,} | {pct(a[-1])} | "
                         f"{pct(a[:-1].min())} | {pct(a[:-1].max())} |")
        lines += ["", "## Rank-monotonicity diagnostics", "",
                  "Shares of profiles, with 95% Wilson intervals for the bounds. "
                  "Positive flags are upper bounds, not observed violations. Missing arcs and "
                  "exact ties (ρ(a,b) = ρ(b,a)) are means per profile, out of m(m-1)/2 pairs.", "",
                  *table_t1(tau_runs)]
    lines += ["", "## PrefLib graph diagnostics", "", *preflib_table(args.preflib)]
    for run in runs:
        check_strict_identities(run)
    if tau_runs:
        lines += ["", "## Winner-set agreement", "",
                  *table_winner_agreement(tau_runs),
                  "", "## Approval ties and final outcome multiplicity", "",
                  *table_approval_ties(tau_runs),
                  "", "## Acyclically defeated winners", "",
                  *table_t4(tau_runs)]
    if alpha_runs:
        lines += ["", "## Bloc concentration (κ sweep)", "", *table_kappa(runs)]
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    tables = ["# Diagnostic tables", "",
              "## Rank monotonicity (n = 1,000)", "", *compact_rank_table(runs, 1000), "",
              "## Rank monotonicity (n = 10,000)", "", *compact_rank_table(runs, 10000), "",
              "## Acyclic defeat (n = 1,000)", "", *compact_acyclic_table(runs)]
    with open(os.path.join(args.out_dir, "diagnostic_tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(tables) + "\n")
    for n in (1000, 10000):
        plot_winner_agreement([r for r in tau_runs if r.n == n],
                              os.path.join(fig_dir, f"winner_agreement_n{n}"))
    plot_rank_bars(runs, os.path.join(fig_dir, "figure_rank_bars"))
    plot_filter_tau(runs, os.path.join(fig_dir, "figure_filter_tau"))
    plot_filter_kappa(runs, os.path.join(fig_dir, "figure_filter_kappa"))
    plot_winner_agreement_kappa(runs, os.path.join(fig_dir, "winner_agreement_kappa_n1000"))
    print(f"Written {args.out_dir}/summary.md, diagnostic_tables.md, figures/")


if __name__ == "__main__":
    main()
