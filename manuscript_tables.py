"""Write the manuscript's exact LaTeX tables from AVMR and PrefLib results."""

from __future__ import annotations

import numpy as np

import summarize_experiments as summary
from run_preflib_rank_monotonicity import RULE, group_statistics


LABELS = ("parameters", "preflib", "acyclic-defeat", "diagnostics-main", "diagnostics-large")


def culture_name(culture):
    return summary.CULTURE_LABEL[culture].removesuffix(" (strict)")


def table(caption, label, columns, header, rows, *, font="small", colsep="3pt"):
    return "\n".join([
        r"\begin{table}[htbp]",
        r"\centering",
        "\\" + font,
        rf"\setlength{{\tabcolsep}}{{{colsep}}}",
        rf"\caption{{{caption}}}\label{{tab:{label}}}",
        rf"\begin{{tabularx}}{{\linewidth}}{{{columns}}}",
        r"\toprule",
        header + r" \\",
        r"\midrule",
        *(" & ".join(map(str, row)) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
        "",
    ])


def parameter_table(runs):
    rows = []
    main_grid = next(run.data["target_share"] for run in runs if (run.sweep, run.n) == ("tau", 1000))
    for label, sweep, n in (("Main", "tau", 1000), ("Large electorate", "tau", 10000),
                            ("Odd electorate", "tau", 1001), ("Bloc concentration", "alpha", 1000)):
        group = [r for r in runs if (r.sweep, r.n) == (sweep, n)]
        assert group  # The exporter validates all expected archives.
        culture_labels = [("strict blocs" if c == "strict_blocs" else culture_name(c))
                          for c in summary.CULTURE_ORDER if any(r.culture == c for r in group)]
        cultures = "all four" if len(culture_labels) == len(summary.CULTURE_ORDER) else ", ".join(culture_labels)
        (points, profiles, _), = {r.data["winners"].shape[:3] for r in group}
        n_calibrated, = {int(np.isfinite(r.data["target_share"]).sum()) for r in group}
        profile_text = f"{profiles:,}"
        if sweep == "alpha":
            profile_text += rf" for each of {points} values of \(\kappa\)"
            thresholds = r"\(1/m\)"
        elif label != "Main" and all(
            np.array_equal(r.data["target_share"], main_grid, equal_nan=True) for r in group
        ):
            thresholds = "same values"
        else:
            thresholds = rf"{n_calibrated} calibrated values and \(1/m\)"
        rows.append((label, cultures, f"{n:,}", profile_text, thresholds))
    return table(
        r"Synthetic simulation settings. The Profiles column gives the number of profiles per run "
        r"and, in the concentration sweep, per value of \(\kappa\).",
        LABELS[0], "@{}lLrLL@{}", r"Run & Cultures & \(n\) & Profiles & \(\tau\)", rows)


def preflib_table(stage1):
    groups = {"political election": "Political elections", "organisational election":
              "Organisational elections", "political poll": "Political polls", None: "Total"}
    rows = []
    for group, rule, count, ballots, lo, hi, density, cyclic, not_sc, cw, bound in group_statistics(stage1):
        absolute = rule == RULE["absolute"]
        head = (groups[group], count, f"{lo}--{hi}") if absolute else ("", "", "")
        relation = r"\(\succ_M\)" if absolute else r"\(\succ_R\)"
        rows.append((*head, relation, f"{density:.2f}", cyclic, not_sc, cw, bound))
        if group is None and absolute:
            total_ballots = ballots
    return table(
        rf"Majority graphs of the PrefLib profiles ({total_ballots:,} ballot records across files, "
        r"before excluding abstentions). \(m\) is the number of candidates listed by PrefLib, "
        r"write-in names included. Arc density (Section~\ref{sec:synthetic}): mean over the profiles. "
        r"The count columns count profiles; \(S\) not s.c.\ counts profiles whose Smith set is not "
        r"strongly connected.",
        LABELS[1], "@{}Lrccccccc@{}",
        r"Group & Profiles & \(m\) & Relation & \shortstack{Arc\\density} & Cyclic & "
        r"\shortstack{\(S\) not\\s.c.} & \shortstack{Condorcet\\winner} & \shortstack{Graph\\condition}",
        rows)


def defeat_table(runs):
    rows = []
    for run, shares, lo, hi in summary.acyclic_defeat_rows(runs, 1000):
        relations = range(1 if run.strict else 2)
        cells = [" / ".join("0" if s[k] == 0 else rf"{100 * s[k]:.1f}\%" for k in relations)
                 for s in shares]
        bounds = " / ".join(rf"{100 * lo[k]:.1f}--{100 * hi[k]:.1f}\%" for k in relations)
        rows.append((culture_name(run.culture), *cells, bounds))
    profiles, = {r.data["winners"].shape[1] for r in runs if r.sweep == "tau" and r.n == 1000}
    return table(
        r"Share of elections in which at least one possible winner is acyclically defeated, "
        rf"at \(\tau=1/m\), with 1,000 voters and {profiles:,} simulated profiles per row. "
        r"Where two values are shown, they correspond to \(\succ_M\) and \(\succ_R\), in that order. "
        r"The AVR-family range excludes MAVR.",
        LABELS[2], r"@{}l*{6}{>{\hsize=.9\hsize\raggedright\arraybackslash}X}"
        r">{\hsize=1.6\hsize\raggedright\arraybackslash}X@{}",
        r"Culture & AV & AV--MR & AV--MR\(_R\) & Majority-approval\(_M\) & "
        r"Majority-approval\(_R\) & MAVR & AVR family", rows, font="footnotesize", colsep="2.5pt")


def diagnostic_table(runs, n, label):
    rows = [(culture_name(culture), rf"\({relation}\)",
             *(cell.replace("%", r"\%") for cell in cells))
            for culture, relation, cells in summary.compact_rank_rows(runs, n)]
    profiles, = {r.data["winners"].shape[1] for r in runs if r.sweep == "tau" and r.n == n}
    n_tex = f"{n:,}".replace(",", "{,}") if n >= 10000 else str(n)
    return table(
        rf"Rank-monotonicity diagnostics, \(n={n_tex}\), {profiles:,} profiles per row.",
        label, "@{}XcLrLLL@{}",
        r"Culture & Relation & Arc density & Cyclic & \(S\) not s.c. & Graph condition & Filter, \(\tau=1/m\)",
        rows)


def render_tables(runs, stage1, out):
    tables = [parameter_table(runs), preflib_table(stage1), defeat_table(runs),
              diagnostic_table(runs, 1000, LABELS[3]), diagnostic_table(runs, 10000, LABELS[4])]
    out.mkdir(parents=True, exist_ok=True)
    for i, tex in enumerate(tables, 1):
        (out / f"Table{i}.tex").write_text(tex, encoding="utf-8", newline="\n")
