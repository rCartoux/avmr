"""Draw the manuscript's six publication figures from computed AVMR outputs."""

from __future__ import annotations

import os
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np

import plot_burlington_majority_graphs as graph
import summarize_experiments as summary

FIG_WIDTH = 370  # PDF/PostScript points; manuscript placement is 372 TeX pt (~370.6 bp).
SIZES = (1000, 10000)
CULTURES = ("ic", "strict_blocs", "iwo", "iwo_blocs")
BLOCS = ("strict_blocs", "iwo_blocs")
STYLES = {
    "ic": ("IC", "#003359", "o"),
    "strict_blocs": ("Strict blocs", "#975000", "s"),
    "iwo": ("IWO", "#006449", "^"),
    "iwo_blocs": ("IWO blocs", "#96528c", "D"),
}
ABS, REL = r"$\succ_M$", r"$\succ_R$"
SOLID, DASHED = "-", (0, (4, 2))
GRAPH, FILTER = "#dedede", "#303030"


def canvas(height):
    return plt.figure(figsize=(FIG_WIDTH / 72, height / 72))


def axis(fig, left, bottom, width, height):
    return fig.add_axes([left, bottom, width, height])


def chart(ax, title):
    ax.set_title(title, loc="left", pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d2d2d2", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, pad=3)
    ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))


def series(ax, culture, x, y, style, every=None):
    _, color, marker = STYLES[culture]
    ax.plot(x, y, color=color, marker=marker, linestyle=style, lw=1.15,
            ms=4.3, mec=color, mew=0.85, mfc=color if style == SOLID else "white",
            markevery=every)


def legend(fig, cultures, lines, relations=None):
    if cultures:
        handles = []
        for key in cultures:
            name, color, marker = STYLES[key]
            handles.append(Line2D([], [], color=color, marker=marker, ms=4.5, lw=0,
                                  label=(relations or {}).get(key, name)))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.115),
                   ncols=len(handles), columnspacing=1.2)
    handles = [Line2D([], [], color="#202020", lw=1.15, ls=style, label=label)
               for style, label in lines]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.04), ncols=2)


def two_panels(titles, ylabel, xlabel):
    fig = canvas(222)
    axes = [axis(fig, x, 0.35, 0.375, 0.535) for x in (0.12, 0.595)]
    for ax, title in zip(axes, titles):
        chart(ax, title)
    fig.text(0.024, 0.6175, ylabel, rotation=90, ha="center", va="center")
    fig.text(0.52, 0.235, xlabel, ha="center")
    return fig, axes


def rank_bars(tau):
    fig = canvas(275)
    panels = [
        (axis(fig, 0.12, 0.56, 0.85, 0.36), "(a) IC, strict blocs and relative weak-order settings",
         list(zip(CULTURES, (0, 0, 1, 1)))),
        (axis(fig, 0.12, 0.115, 0.22, 0.26), f"(b) IWO blocs, {ABS}", [("iwo_blocs", 0)]),
    ]
    for ax, title, groups in panels:
        chart(ax, title)
        values = []
        for i, (culture, relation) in enumerate(groups):
            for j, n in enumerate(SIZES):
                d = tau[culture, n].data
                values.append((2.5 * i + j, 100 * d["graph_bound"][0, :, relation].mean(),
                               100 * d["filter"][0, :, -1, relation].mean()))
        top = 1.22 * max(v[1] for v in values)
        for x, graph, filt in values:
            ax.bar(x, graph, width=0.77, fc=GRAPH, ec="#454545", lw=0.55)
            ax.bar(x, filt, width=0.77, fc=FILTER)
            space = 9 / (ax.get_position().height * 275) * top
            # If the filter label will not fit inside the light bar, place both above it.
            base = graph if graph - filt < 1.3 * space else filt
            ax.text(x, max(graph, base + space) + 0.016 * top, f"{graph:.2f}",
                    ha="center", va="bottom")
            ax.text(x, base + 0.016 * top, f"{filt:.2f}" if filt else "0",
                    fontweight="bold", ha="center", va="bottom")
        ax.set(xlim=(-0.57, values[-1][0] + 0.57), ylim=(0, top), ylabel="Profiles (%)")
        ax.set_yticks(range(6) if len(groups) > 1 else range(0, 26, 5))
        ax.set_xticks([v[0] for v in values], [f"{n:,}" for _ in groups for n in SIZES])
        if len(groups) > 1:
            for i, (culture, relation) in enumerate(groups):
                label = STYLES[culture][0] + (f", {REL}" if relation else "")
                ax.text(2.5 * i + 0.5, -0.185, label, transform=ax.get_xaxis_transform(),
                        ha="center", va="top")
    fig.text(0.125, 0.018, "Voters per profile", va="bottom")
    fig.legend(handles=[Patch(fc=GRAPH, ec="#454545", lw=0.55, label="Graph condition"),
                        Patch(fc=FILTER, label=r"Filter at $\tau=1/m$")],
               loc="center left", bbox_to_anchor=(0.42, 0.25))
    return fig


def threshold_filter(tau):
    titles = (f"(a) IWO blocs, {ABS}", "(b) Other settings")
    fig, axes = two_panels(titles, "Profiles passing the filter (%)",
                           "Target approved share (%)")
    groups = [[("iwo_blocs", 0)], list(zip(CULTURES, (0, 0, 1, 1)))]
    for ax, group in zip(axes, groups):
        for i, (culture, relation) in enumerate(group):
            for j, (n, style) in enumerate(zip(SIZES, (SOLID, DASHED))):
                d = tau[culture, n].data
                target = d["target_share"].astype(float)
                measured = d["approved_share"][0].mean(axis=0)
                x = 100 * np.where(np.isnan(target), measured, target)
                y = 100 * d["filter"][0, :, :, relation].mean(axis=0)
                order = np.argsort(x)
                series(ax, culture, x[order], y[order], style, ((i + j) % 3, 3))
                if culture == "iwo_blocs" and n == 10000:
                    ax.axvline(x[-1], color="#606060", ls=":", lw=0.9, zorder=1)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.025 * top, top)
    legend(fig, CULTURES, [(SOLID, "1,000 voters"), (DASHED, "10,000 voters")],
           {"iwo": f"IWO, {REL}", "iwo_blocs": f"IWO blocs, {REL}"})
    return fig


def kappa_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(0.0078, 130)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.minorticks_off()
    ax.axvline(1, color="#606060", ls=":", lw=0.9, zorder=1)


def concentration_filter(alpha):
    fig, axes = two_panels((f"(a) IWO blocs, {ABS}", "(b) Strict and IWO blocs"),
                           "Profiles (%)", r"Dirichlet $\kappa$ (log scale)")
    for ax, group in zip(axes, [[("iwo_blocs", 0)], [("strict_blocs", 0), ("iwo_blocs", 1)]]):
        for i, (culture, relation) in enumerate(group):
            d = alpha[culture].data
            series(ax, culture, d["alphas"], 100 * d["graph_bound"][:, :, relation].mean(1),
                   SOLID, (i, 2))
            series(ax, culture, d["alphas"], 100 * d["filter"][:, :, 0, relation].mean(1),
                   DASHED, (1 - i, 2))
        kappa_axis(ax)
        top = ax.get_ylim()[1]
        ax.set_ylim(-0.025 * top, top)
    legend(fig, BLOCS, [(SOLID, "Graph condition"), (DASHED, r"Filter at $\tau=1/m$")],
           {"iwo_blocs": f"IWO blocs, {REL} in (b)"})
    return fig


def winner_agreement(runs, kappa=False):
    xlabel = r"Dirichlet $\kappa$ (log scale)" if kappa else "Mean approved share (%)"
    fig, axes = two_panels(("(a) Agreement with AV", "(b) With Smith-set rules"),
                           "Identical winner sets (%)", xlabel)
    for panel, (ax, (_, pairs)) in enumerate(zip(axes, summary.WINNER_PANELS)):
        for i, run in enumerate(runs):
            for j, (subject, other, _) in enumerate(pairs):
                if run.strict and subject == "AVMR-rel":
                    continue
                shares = 100 * summary.equal_share(run, subject, other)
                style = [SOLID, DASHED][j]
                if kappa:
                    series(ax, run.culture, run.data["alphas"], shares[:, 0], style,
                           ((i + j) % 2, 2))
                else:
                    x, order = summary._tau_axis(run)
                    series(ax, run.culture, x[order], shares[0, order], style, ((i + j) % 3, 3))
        if kappa:
            kappa_axis(ax)
        else:
            ax.set_xlim(0, 100)
            ax.set_xticks([0, 25, 50, 75, 100])
        ticks = [20, 40, 60, 80, 100]
        if panel:
            ticks = [80, 85, 90, 95, 100] if kappa else [40, 60, 80, 100]
        ax.set_yticks(ticks)
        ax.set_ylim(top=102)
    legend(fig, [run.culture for run in runs], [(SOLID, "AV–MR"), (DASHED, r"AV–MR$_R$")])
    return fig


def burlington(preflib_file):
    f = graph.read(preflib_file)
    active = graph._non_abstaining_mask(f.levels)
    pw, n = graph._build_pairwise_matrix(f.levels[active], f.counts[active])
    absolute = graph._majority_relation(pw, n, "absolute")
    relative = graph._majority_relation(pw, n, "relative")
    order = graph.circle_order(relative)
    angles = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / len(order)
    pos = {c: np.array([np.cos(t), np.sin(t)]) for c, t in zip(order, angles)}
    names = [graph.LABELS.get(name, name).split()[-1] for name in f.alternatives]
    extras = [(a, b) for a in order for b in order if relative[a, b] and not absolute[a, b]]
    counts = {(a, b): f"{int(pw[a, b]):,}–{int(pw[b, a]):,}" for a, b in extras}
    badges = {counts[pair]: str(i) for i, pair in enumerate(extras, 1)}
    if (n, int(absolute.sum()), int(relative.sum()), len(badges)) != (8980, 10, 15, 5):
        raise ValueError("Unexpected Burlington ballot or graph counts")
    fig = canvas(272)
    axes = [axis(fig, x, 0.295, 0.475, 0.64) for x in (0.012, 0.513)]
    # Draw the original graph paths, not a vector wrapper around the upstream PNG.
    with patch.object(graph, "NODE_RADIUS", 0.30), patch.object(graph, "ONLY_R", "#442244"):
        graph.draw(axes[0], absolute, pos, names, pw, f"(a) Absolute {ABS} (10 arcs)")
        graph.draw(axes[1], relative, pos, names, pw, f"(b) Relative {REL} (15 arcs)", other=absolute)
    for ax in axes:
        ax.set(xlim=(-1.27, 1.27), ylim=(-1.35, 1.35))
        ax.title.set_fontsize(10)
        for arrow in (p for p in ax.patches if isinstance(p, FancyArrowPatch)):
            arrow.set_mutation_scale(9)
        for text in ax.texts:
            label = text.get_text()
            text.set_fontsize(8.5)
            if label in badges:
                badge = badges[label]
                text.set_text(badge)
                text.set_fontsize(9)
                text.set_fontweight("bold")
                text.set_color("#202020")
                x, y = text.get_position()
                dx, dy = {"1": (0, -0.075), "3": (-0.06, -0.11),
                          "4": (0, -0.075)}.get(badge, (0, 0))
                text.set_position((x + dx, y + dy))
    fig.text(0.25, 0.265, "Dashed arc", fontweight="bold")
    fig.text(0.75, 0.265, "Pairwise counts", ha="right", fontweight="bold")
    for i, (a, b) in enumerate(extras, 1):
        y = 0.26 - 0.043 * i
        fig.text(0.25, y, str(i))
        fig.text(0.295, y, f"{names[a]} → {names[b]}")
        fig.text(0.75, y, counts[a, b], ha="right")
    return fig


def render_figures(tau, alpha, preflib, out):
    """Render vector EPS; preserve the manuscript assets' canonical line endings."""
    generators = [
        lambda: rank_bars(tau),
        lambda: threshold_filter(tau),
        lambda: concentration_filter(alpha),
        lambda: burlington(preflib),
        lambda: winner_agreement([tau[c, 1000] for c in CULTURES]),
        lambda: winner_agreement([alpha[c] for c in BLOCS], kappa=True),
    ]
    out.mkdir(parents=True, exist_ok=True)
    os.environ["SOURCE_DATE_EPOCH"] = "1796191024"  # Pinned AVMR commit timestamp.
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "mathtext.fontset": "dejavusans",
        "axes.labelsize": 9, "axes.titlesize": 10, "axes.linewidth": 0.65,
        "legend.fontsize": 9, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    for i, render in enumerate(generators, 1):
        fig = render()
        fig.canvas.draw()
        outside = []
        for t in fig.findobj(Text):
            if t.get_visible() and t.get_text() and not t.get_clip_on():
                b = t.get_window_extent()
                if not (fig.bbox.contains(b.x0, b.y0) and fig.bbox.contains(b.x1, b.y1)):
                    outside.append(t.get_text())
        if outside:
            raise ValueError(f"Fig{i} text beyond canvas: {outside}")
        path = out / f"Fig{i}.eps"
        fig.savefig(path)
        eps = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(eps.replace(b"\n", b"\r\n"))
        plt.close(fig)
