"""PrefLib rank-monotonicity pipeline: parser, graph condition and approval filter.

Run with ``.venv/bin/python -m pytest`` from the repository root (the test
imports the top-level script ``run_preflib_rank_monotonicity``).
"""

import hypothesis.strategies as st
import numpy as np
from hypothesis import given, settings

from plot_burlington_majority_graphs import approve_top_ranked_classes
from run_preflib_rank_monotonicity import Election, approval_matrix, cutoffs, stage1, stage2
from src.preflib_io import read
from src.rank_monotonicity import vulnerability_filter, graph_condition
from src.voting_rules_v2 import (
    MAJORITY_KINDS,
    _approval_scores,
    _build_pairwise_matrix,
    _majority_relation,
    approval_multiple_runoffs_v2,
)

A, B, C, D = range(4)

# Rank-monotonicity counterexample as a PrefLib file (1 = a, ..., 4 = d).
COUNTEREXAMPLE_SOC = """\
# FILE NAME: test.soc
# TITLE: Rank-monotonicity counterexample
# DATA TYPE: soc
# NUMBER ALTERNATIVES: 4
# NUMBER VOTERS: 6
# ALTERNATIVE NAME 1: a
# ALTERNATIVE NAME 2: b
# ALTERNATIVE NAME 3: c
# ALTERNATIVE NAME 4: d
2: 1,2,3,4
1: 3,4,1,2
1: 3,1,4,2
2: 4,1,2,3
"""
# Approval sets of the counterexample, in file order: abc|d, cd|ab, c|adb, d|abc.
COUNTEREXAMPLE_APPROVALS = np.array(
    [[1, 1, 1, 0], [0, 0, 1, 1], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=bool,
)


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Parser: how each PrefLib data type becomes a weak order
# ---------------------------------------------------------------------------


def test_partial_and_tied_rankings_put_omitted_candidates_at_the_bottom(tmp_path):
    f = read(_write(tmp_path, "x.toi", """\
# DATA TYPE: toi
# NUMBER ALTERNATIVES: 4
3: 2, {1,3}
1: 4
"""))
    # Ranked classes get r, r-1, ..., 1; unranked candidates get 0.
    np.testing.assert_array_equal(f.levels, [[1, 2, 1, 0], [0, 0, 0, 1]])
    np.testing.assert_array_equal(f.counts, [3, 1])
    assert f.n_voters == 4


def test_categories_are_levels_and_uncategorized_candidates_join_the_lowest(tmp_path):
    f = read(_write(tmp_path, "x.cat", """\
# DATA TYPE: cat
# NUMBER ALTERNATIVES: 4
# NUMBER CATEGORIES: 3
# CATEGORY NAME 1: 2
# CATEGORY NAME 2: 1
# CATEGORY NAME 3: 0
5: {1,2}, {}, 3
"""))
    np.testing.assert_array_equal(f.levels, [[2, 2, 0, 0]])
    assert f.categories == ["2", "1", "0"]
    assert f.n_uncategorized == 5  # candidate 4, for 5 voters


# ---------------------------------------------------------------------------
# End to end on a counterexample
# ---------------------------------------------------------------------------


def test_counterexample_passes_both_bounds_and_really_fails(tmp_path):
    f = read(_write(tmp_path, "test.soc", COUNTEREXAMPLE_SOC))
    levels = np.repeat(f.levels, f.counts.astype(int), axis=0)
    approvals = np.repeat(COUNTEREXAMPLE_APPROVALS, f.counts.astype(int), axis=0)
    e = Election("test", "test", f, grades=False, n_levels=0)

    # Stage 1: strict rankings, so both relations coincide and pass the bound.
    res = stage1(e)
    for kind in MAJORITY_KINDS:
        assert res[kind]["graph_bound"]
        assert not res[kind]["smith_sc"]

    # With fixed approvals, AV-MR elects d and the filter finds (x=d, z=c, y=a).
    flt = vulnerability_filter(res["absolute"]["beats"], _approval_scores(approvals))
    assert flt.winners == (D,)
    assert (D, C, A) in flt.witnesses
    assert approval_multiple_runoffs_v2(levels, approvals) == [D]

    # The violation is real: the voter c|adb raises d above a and d loses to c.
    raised = levels.copy()
    raised[3] = [2, 1, 4, 3]  # c > d > a > b
    assert approval_multiple_runoffs_v2(raised, approvals) == [C]

    # The pipeline's own cutoffs run one filter per cutoff (k = 1 .. m - 1).
    rows = stage2(e, res["absolute"]["beats"])
    assert [r["cutoff"] for r in rows] == [1, 2, 3]
    assert all(winner.isdecimal() for row in rows for winner in row["winners"].split("; "))


def test_ranking_cutoffs_never_approve_the_bottom_class(tmp_path):
    f = read(_write(tmp_path, "x.soi", """\
# DATA TYPE: soi
# NUMBER ALTERNATIVES: 4
1: 1, 2, 3, 4
1: 3
"""))
    e = Election("test", "test", f, grades=False, n_levels=0)
    tops = [approval_matrix(e, k) for k in cutoffs(e)]
    np.testing.assert_array_equal(tops[0], [[1, 0, 0, 0], [0, 0, 1, 0]])
    # The last candidate of a complete order and the unranked ones stay unapproved.
    np.testing.assert_array_equal(tops[-1], [[1, 1, 1, 0], [0, 0, 1, 0]])


def test_ranking_cutoffs_count_indifference_classes(tmp_path):
    # (abc) d e with k = 2: d is in the second class, so it is approved.
    f = read(_write(tmp_path, "x.toc", """\
# DATA TYPE: toc
# NUMBER ALTERNATIVES: 5
1: {1, 2, 3}, 4, 5
1: 5, {1, 2}
"""))
    e = Election("test", "test", f, grades=False, n_levels=0)
    np.testing.assert_array_equal(approval_matrix(e, 1), [[1, 1, 1, 0, 0], [0, 0, 0, 0, 1]])
    np.testing.assert_array_equal(approval_matrix(e, 2), [[1, 1, 1, 1, 0], [1, 1, 0, 0, 1]])
    # The bottom class (e; the unranked c and d) is never approved.
    np.testing.assert_array_equal(approval_matrix(e, 4), [[1, 1, 1, 1, 0], [1, 1, 0, 0, 1]])


def test_burlington_cutoff_never_approves_unranked_candidates():
    levels = np.array([[2, 1, 2, 0], [3, 2, 1, 1], [0, 0, 0, 0]])
    np.testing.assert_array_equal(
        approve_top_ranked_classes(levels, 1),
        [[True, False, True, False], [True, False, False, False], [False] * 4],
    )
    np.testing.assert_array_equal(
        approve_top_ranked_classes(levels, 3),
        [[True, True, True, False], [True] * 4, [False] * 4],
    )


# ---------------------------------------------------------------------------
# Graph bound
# ---------------------------------------------------------------------------


def _relation(n, arcs):
    beats = np.zeros((n, n), dtype=bool)
    for a, b in arcs:
        beats[a, b] = True
    return beats


def test_graph_bound_on_the_forced_four_candidate_configuration():
    # C4: x = 0, z = 1, t = 2 form a 3-cycle, y = 3 beats z, no arc x-y.
    assert graph_condition(_relation(4, [(1, 0), (0, 2), (2, 1), (3, 1)]))
    # With the arc x -> y, the Smith set becomes strongly connected.
    assert not graph_condition(
        _relation(4, [(1, 0), (0, 2), (2, 1), (3, 1), (0, 3)]))
    # A Condorcet winner above the same 3-cycle: Smith set {y}.
    assert not graph_condition(
        _relation(4, [(1, 0), (0, 2), (2, 1), (3, 0), (3, 1), (3, 2)]))
    # Acyclic but incomplete relation: no defeated shielded candidate.
    assert not graph_condition(_relation(4, [(0, 1), (2, 3)]))


def test_filter_reports_all_defeaters_of_an_upstream_witness():
    # x, a, b form a cycle. z can reach x through a, but x cannot reach z.
    x, a, b, z, y1, y2 = range(6)
    beats = _relation(6, [(x, a), (a, b), (b, x), (z, a), (y1, z), (y2, z)])
    scores = np.array([2, 4, 1, 3, 0, 0], dtype=float)

    assert graph_condition(beats)
    flt = vulnerability_filter(beats, scores)
    assert flt.winners == (x,)
    assert flt.witnesses == ((x, a, z), (x, z, y1), (x, z, y2))

    scores[z] = scores[x] + 1e-12  # within the score tolerance
    assert vulnerability_filter(beats, scores).witnesses == ((x, a, z),)


profiles = st.integers(4, 6).flatmap(lambda m: st.lists(
    st.lists(st.integers(0, 3), min_size=m, max_size=m), min_size=1, max_size=9))


@settings(max_examples=300, deadline=None)
@given(profiles)
def test_filter_never_passes_where_the_graph_bound_fails(rows):
    """Stage 1 is a valid screen: graph bound False => filter False at every cutoff.

    Approvals are top-c level cutoffs, hence admissible.
    """
    levels = np.array(rows, dtype=float)
    pw = _build_pairwise_matrix(levels)
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(*pw, kind)
        bound = graph_condition(beats)
        for c in range(1, 4):
            flt = vulnerability_filter(beats, _approval_scores(levels >= 4 - c))
            assert bound or not flt.possibly_vulnerable


@settings(max_examples=200, deadline=None)
@given(st.integers(3, 7).flatmap(lambda m: st.lists(
    st.lists(st.booleans(), min_size=m, max_size=m), min_size=1, max_size=15)))
def test_dichotomous_ballots_never_pass_the_graph_bound(rows):
    """Why approval-only files are skipped: their majority relation is acyclic."""
    levels = np.array(rows, dtype=float)
    pw = _build_pairwise_matrix(levels)
    for kind in MAJORITY_KINDS:
        assert not graph_condition(_majority_relation(*pw, kind))
