"""Absolute and relative majority graphs of the 2009 Burlington mayoral election.

Reads PrefLib file 00005-00000002.toi as a
weak-order profile (unranked candidates tied at the bottom), builds the
relations >_M and >_R, and draws both as directed graphs with the candidates
on a circle, clockwise in relative-majority order. Nodes use the candidate
names in the PrefLib header. Also report AV and absolute
AV–MR outcomes when voters approve their top one, two or three ranked classes.

Usage:
    .venv/bin/python plot_burlington_majority_graphs.py [--cache data/preflib] \
         [-o output/figures/figure_burlington_graphs]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

from src.preflib_io import fetch, read  # noqa: E402
from src.voting_rules_v2 import (  # noqa: E402
    _build_pairwise_matrix,
    _majority_relation,
    _non_abstaining_mask,
    approval_multiple_runoffs_v2,
    approval_v2,
)

FILE = "datasets/00005 - burlington/00005-00000002.toi"
LABELS = {"Write-In": "write-in"}
NODE_RADIUS = 0.17
ONLY_R = "tab:orange"


def circle_order(beats_r: np.ndarray) -> list[int]:
    """Candidates sorted by number of >_R wins, which is the order of >_R when it is linear."""
    wins = beats_r.sum(axis=1)
    order = list(np.argsort(-wins, kind="stable"))
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if not beats_r[a, b]:
                raise ValueError(">_R is not a linear order")
    return order


def approve_top_ranked_classes(levels: np.ndarray, k: int) -> np.ndarray:
    """Approve up to k recorded classes on each ballot; level 0 is unranked."""
    cutoff = np.maximum(1, levels.max(axis=1, keepdims=True) - k + 1)
    return levels >= cutoff


def draw(ax, beats: np.ndarray, pos: dict[int, np.ndarray], names: list[str],
         pw: np.ndarray, title: str, other: np.ndarray | None = None) -> None:
    """Arcs of ``beats``; arcs missing from ``other`` are drawn dashed, in colour, with counts."""
    m = len(names)
    for a in range(m):
        for b in range(m):
            if not beats[a, b]:
                continue
            extra = other is not None and not other[a, b]
            u = (pos[b] - pos[a]) / np.linalg.norm(pos[b] - pos[a])
            ax.add_patch(FancyArrowPatch(
                pos[a] + NODE_RADIUS * u, pos[b] - NODE_RADIUS * u,  # node border to border
                arrowstyle="-|>", mutation_scale=14, shrinkA=0, shrinkB=0,
                connectionstyle="arc3,rad=0.06",
                color=ONLY_R if extra else "0.25", lw=1.6 if extra else 1.1,
                linestyle=(0, (4, 2)) if extra else "-", zorder=1))
            if extra:
                mid = (pos[a] + pos[b]) / 2
                ax.text(*mid, f"{int(pw[a, b]):,}–{int(pw[b, a]):,}", fontsize=7.5,
                        ha="center", va="center", color=ONLY_R, zorder=3,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    for a in range(m):
        ax.add_patch(plt.Circle(pos[a], NODE_RADIUS, fc="white", ec="0.1", lw=1.2, zorder=2))
        ax.text(*pos[a], LABELS.get(names[a], names[a]).replace(" ", "\n"), fontsize=8.5,
                ha="center", va="center", zorder=3)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.3, 1.3)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cache", default="data/preflib", help="download cache directory")
    p.add_argument("-o", "--output", default="output/figures/figure_burlington_graphs",
                   help="output path without extension (.png is written)")
    args = p.parse_args()

    f = read(fetch(FILE, Path(args.cache)))
    active = _non_abstaining_mask(f.levels)
    levels, counts = f.levels[active], f.counts[active]
    pw, n = _build_pairwise_matrix(levels, counts)
    beats_m = _majority_relation(pw, n, "absolute")
    beats_r = _majority_relation(pw, n, "relative")
    order = circle_order(beats_r)
    m = len(order)
    names = f.alternatives
    angles = np.pi / 2 - 2 * np.pi * np.arange(m) / m  # clockwise from the top
    pos = {c: np.array([np.cos(t), np.sin(t)]) for c, t in zip(order, angles)}

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw(axes[0], beats_m, pos, names, pw,
         f"(a) Absolute relation $\\succ_M$ ({int(beats_m.sum())} arcs)")
    draw(axes[1], beats_r, pos, names, pw,
         f"(b) Relative relation $\\succ_R$ ({int(beats_r.sum())} arcs)", other=beats_m)
    fig.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{args.output}.png", dpi=150, bbox_inches="tight")
    print("circle order:", [names[c] for c in order])
    for k in (1, 2, 3):
        approvals = approve_top_ranked_classes(levels, k)
        av = approval_v2(approvals, weights=counts)
        avmr = approval_multiple_runoffs_v2(levels, approvals, (pw, n), weights=counts)
        print(f"top {k} ranked classes: AV {[names[c] for c in av]}, "
              f"AV–MR {[names[c] for c in avmr]}")
    print(f"Written {args.output}.png")


if __name__ == "__main__":
    main()
