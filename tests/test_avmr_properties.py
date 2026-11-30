"""Checks of AV–MR, majority-approval and the vulnerability diagnostics.

* Acyclic defeat under majority-approval_M.
* Four-candidate configurations of the vulnerability filter.
* Strongly connected Smith set: AV-MR = majority-approval_M, and
  AV-MR_R = majority-approval_R, when the Smith set is strongly connected.
* Rank monotonicity of majority-approval_M and majority-approval_R.
* Filter => graph condition => a majority cycle
  and a Smith set that is not strongly connected.

Graph-level claims are checked exhaustively on every asymmetric relation over
four candidates, with every weak order of the approval scores. Profile-level
claims are checked with Hypothesis on weak-order profiles with admissible
approvals (each voter approves her levels at or above a cutoff).

Run with ``.venv/bin/python -m pytest tests/test_avmr_properties.py``.
"""

import itertools

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings

from src.rank_monotonicity import vulnerability_filter, graph_condition
from src.voting_rules_v2 import (
    MAJORITY_KINDS,
    _approval_scores,
    _build_pairwise_matrix,
    _find_max_tied,
    _majority_relation,
    _multiple_runoffs_core,
    _top_cycle,
    _transitive_closure,
    approval_multiple_runoffs_v2,
    majority_approval_m_v2,
    majority_approval_r_v2,
)

A, B, C, D = range(4)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def all_relations(m):
    """Every asymmetric relation on m candidates (3 ** (m(m-1)/2) of them)."""
    pairs = list(itertools.combinations(range(m), 2))
    for states in itertools.product((0, 1, 2), repeat=len(pairs)):
        beats = np.zeros((m, m), dtype=bool)
        for (a, b), s in zip(pairs, states):
            if s == 1:
                beats[a, b] = True
            elif s == 2:
                beats[b, a] = True
        yield beats


def random_relation(m, rng):
    beats = np.zeros((m, m), dtype=bool)
    for a, b in itertools.combinations(range(m), 2):
        s = rng.integers(3)
        if s == 1:
            beats[a, b] = True
        elif s == 2:
            beats[b, a] = True
    return beats


def score_patterns(m):
    """Every weak order of m approval scores, as rank vectors (75 for m = 4)."""
    patterns = {tuple(sorted(set(v)).index(x) for x in v)
                for v in itertools.product(range(m), repeat=m)}
    return [np.array(p, dtype=float) for p in sorted(patterns)]


def majority_approval_on(beats, scores):
    """Most approved members of the Smith set of ``beats``."""
    smith = _top_cycle(beats)
    return sorted(smith[i] for i in _find_max_tied(scores[smith]))


def strongly_connected(beats, members):
    reach = _transitive_closure(beats)
    return all(reach[a, b] for a in members for b in members if a != b)


def scenario_winners(beats, reach, scores, p):
    """Possible winners when p is the starting approval winner."""
    upper = [x for x in np.flatnonzero(reach[:, p]) if np.all(~beats[:, x] | reach[x, :])]
    if not upper:
        return [int(p)]
    return [int(upper[i]) for i in _find_max_tied(scores[upper])]


@pytest.fixture(scope="module")
def four_candidate_cases():
    """(beats, scores, filter) for every relation on 4 candidates and score pattern."""
    patterns = score_patterns(4)
    assert len(patterns) == 75
    cases = []
    for beats in all_relations(4):
        for scores in patterns:
            cases.append((beats, scores, vulnerability_filter(beats, scores)))
    assert len(cases) == 729 * 75
    return cases


# ---------------------------------------------------------------------------
# Acyclic defeat under majority-approval_M
# ---------------------------------------------------------------------------


def test_majority_approval_m_can_elect_an_acyclically_defeated_candidate():
    # Levels, higher is better; ballots cab|, c|ab, ab|c, b|ac.
    levels = np.array([[2, 1, 3], [2, 1, 3], [3, 2, 1], [2, 3, 1]], dtype=float)
    approvals = np.array([[1, 1, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0]], dtype=bool)
    pw, n_active = _build_pairwise_matrix(levels)
    np.testing.assert_array_equal(pw, [[0, 3, 2], [1, 0, 2], [2, 2, 0]])
    np.testing.assert_array_equal(_approval_scores(approvals), [2, 3, 2])
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(pw, n_active, kind)
        reach = _transitive_closure(beats)
        assert beats.sum() == 1 and beats[A, B]  # the only arc
        assert _top_cycle(beats) == [A, B, C]
        assert beats[:, B].any() and not reach[B, B]  # b is acyclically defeated
    assert majority_approval_m_v2(levels, approvals) == [B]
    assert majority_approval_r_v2(levels, approvals) == [B]
    for kind in MAJORITY_KINDS:
        assert approval_multiple_runoffs_v2(levels, approvals, majority=kind) == [A]


# ---------------------------------------------------------------------------
# Four-candidate configuration
# ---------------------------------------------------------------------------


def four_candidate_configuration_holds(beats, scores, x, z, y):
    reach = _transitive_closure(beats)
    (t,) = set(range(4)) - {x, y, z}
    component = {c for c in range(4) if c == x or (reach[x, c] and reach[c, x])}
    trio = (x, z, t)
    return all([
        # (i) K(x) = {x, z, t}, and every pair of the trio has an arc (a 3-cycle)
        component == {x, z, t},
        all(beats[a, b] != beats[b, a] for a, b in itertools.combinations(trio, 2)),
        # (ii) y undefeated, y beats z, no arc between x and y
        not beats[:, y].any(), beats[y, z], not beats[x, y], not beats[y, x],
        # (iii) S = C
        _top_cycle(beats) == [0, 1, 2, 3],
        # (iv) alpha(z) > alpha(x) >= alpha(y); approval winners electing x are z or t
        scores[z] > scores[x] >= scores[y],
        all(p in (z, t) for p in _find_max_tied(scores)
            if x in scenario_winners(beats, reach, scores, p)),
    ])


def test_every_four_candidate_witness_has_the_forced_configuration(four_candidate_cases):
    n_witnesses = 0
    for beats, scores, flt in four_candidate_cases:
        for x, z, y in flt.witnesses:
            n_witnesses += 1
            assert four_candidate_configuration_holds(beats, scores, x, z, y), (beats.astype(int), scores, x, z, y)
    assert n_witnesses > 0  # ensure the check is not vacuous


def test_counterexample_matches_four_candidate_configuration():
    # 2 x abc|d, 1 x cd|ab, 1 x c|adb, 2 x d|abc (levels, higher is better).
    levels = np.array([[4, 3, 2, 1]] * 2 + [[2, 1, 4, 3], [3, 1, 4, 2]] + [[3, 2, 1, 4]] * 2,
                      dtype=float)
    approvals = np.array([[1, 1, 1, 0]] * 2 + [[0, 0, 1, 1], [0, 0, 1, 0]] + [[0, 0, 0, 1]] * 2,
                         dtype=bool)
    pw, n_active = _build_pairwise_matrix(levels)
    scores = _approval_scores(approvals)
    beats = _majority_relation(pw, n_active, "absolute")
    flt = vulnerability_filter(beats, scores)
    assert flt.winners == (D,)
    assert flt.witnesses == ((D, C, A),)  # x = d, z = c, y = a, so t = b
    assert four_candidate_configuration_holds(beats, scores, D, C, A)
    assert beats[B, C] and beats[C, D] and beats[D, B]  # the cycle b > c > d > b
    assert _find_max_tied(scores) == [C]  # p = c = z


# ---------------------------------------------------------------------------
# Remark (strongly connected Smith set)
# ---------------------------------------------------------------------------


def test_strongly_connected_smith_set_gives_majority_approval_exhaustive(four_candidate_cases):
    n_checked = 0
    for beats, scores, flt in four_candidate_cases:
        if flt.smith_strongly_connected:
            n_checked += 1
            assert list(flt.winners) == majority_approval_on(beats, scores)
    assert n_checked > 0


@pytest.mark.parametrize("m", [5, 6])
def test_strongly_connected_smith_set_gives_majority_approval_sampled(m):
    rng = np.random.default_rng(m)
    n_checked = 0
    for _ in range(3000):
        beats = random_relation(m, rng)
        if not strongly_connected(beats, _top_cycle(beats)):
            continue
        n_checked += 1
        scores = rng.integers(0, 3, m).astype(float)
        assert _multiple_runoffs_core(beats, scores) == majority_approval_on(beats, scores)
    assert n_checked > 100


# ---------------------------------------------------------------------------
# Profiles: weak orders with admissible approvals
# ---------------------------------------------------------------------------


@st.composite
def profiles(draw, min_m=3, max_m=6, max_n=9, max_level=5):
    """Weak-order levels (n, m) in 0..max_level and admissible approvals (top cutoff)."""
    m = draw(st.integers(min_m, max_m))
    n = draw(st.integers(1, max_n))
    rows = draw(st.lists(st.lists(st.integers(0, max_level), min_size=m, max_size=m),
                         min_size=n, max_size=n))
    cuts = draw(st.lists(st.integers(0, max_level + 1), min_size=n, max_size=n))
    levels = np.array(rows, dtype=float)
    approvals = levels >= np.array(cuts, dtype=float)[:, None]
    return levels, approvals


@settings(max_examples=300, deadline=None)
@given(profiles())
def test_strongly_connected_smith_set_gives_majority_approval_on_profiles(profile):
    levels, approvals = profile
    pw = _build_pairwise_matrix(levels)
    majority_approval_rules = {"absolute": majority_approval_m_v2,
                               "relative": majority_approval_r_v2}
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(*pw, kind)
        if strongly_connected(beats, _top_cycle(beats)):
            assert (approval_multiple_runoffs_v2(levels, approvals, majority=kind)
                    == majority_approval_rules[kind](levels, approvals))


# ---------------------------------------------------------------------------
# Remark (rank monotonicity of majority-approval_M and majority-approval_R)
# ---------------------------------------------------------------------------


def raises(row, approved, x):
    """Every admissible way to move x weakly up in one ballot, other pairs unchanged.

    Levels are doubled so that x can land strictly between two classes (odd
    level), join a class above it (even level), or go strictly above the top
    class; the first move leaves the ballot unchanged. A move is not
    admissible if an unapproved x reaches an approved candidate, or if the
    voter abstains before or after it.
    """
    base = 2 * row.astype(float)
    if np.all(row == row[0]):
        return []
    above = np.unique(base[base > base[x]])
    others = np.arange(len(row)) != x
    levels = [base[x], *(above - 1), *above]
    if np.any(others & (base >= base[x])):  # x is not already alone at the top
        levels.append(base.max() + 1)
    moves = []
    for level in levels:
        new = base.copy()
        new[x] = level
        if not approved[x] and np.any(approved & others & (new <= level)):
            continue
        if np.all(new == new[0]):
            continue
        moves.append(new)
    return moves


def test_raise_reproduces_rank_monotonicity_violation():
    """Raising d above a can give the more-approved c a return beatpath."""
    levels = np.array([[4, 3, 2, 1]] * 2 + [[2, 1, 4, 3], [3, 1, 4, 2]] + [[3, 2, 1, 4]] * 2,
                      dtype=float)
    approvals = np.array([[1, 1, 1, 0]] * 2 + [[0, 0, 1, 1], [0, 0, 1, 0]] + [[0, 0, 0, 1]] * 2,
                         dtype=bool)
    # Voter c|adb, doubled levels a=6, b=2, c=8, d=4. The unapproved d may stay,
    # go just below a, tie a, or go just below c; it may not tie the approved c.
    moves = raises(levels[3], approvals[3], D)
    assert [m[D] for m in moves] == [4, 5, 7, 6]
    assert approval_multiple_runoffs_v2(levels, approvals) == [D]
    failing = []
    for moved in moves:
        new_levels = 2 * levels
        new_levels[3] = moved
        if D not in approval_multiple_runoffs_v2(new_levels, approvals):
            failing.append(moved.tolist())
    assert [6, 2, 8, 7] in failing  # c > d > a > b: AV-MR elects c


def test_raises_include_moving_x_strictly_above_the_top_class():
    # Ballot cdb|a, levels a=0, b=1, c=3, d=2: d may stay, tie c, or go above c.
    row = np.array([0, 1, 3, 2], dtype=float)
    approved = np.array([0, 1, 1, 1], dtype=bool)
    assert [m[D] for m in raises(row, approved, D)] == [4, 5, 6, 7]
    # x already alone at the top: only the unchanged ballot.
    assert len(raises(np.array([0, 1, 2, 3], dtype=float), approved, D)) == 1
    # x tied at the top: it can still break the tie upward.
    assert [m[D] for m in raises(np.array([0, 1, 3, 3], dtype=float), approved, D)] == [6, 7]


def all_group_raise_relations(levels, approvals, x, kind):
    """Majority relation after every group raise of x (each voter: any move or none).

    By Lemma 3 only the comparisons between x and the other candidates change,
    so the reachable outcomes are the sums of the voters' changes to them.
    """
    m = levels.shape[1]

    def counts(row):  # (x preferred to c, c preferred to x) for each c
        return np.concatenate([row[x] > row, row > row[x]]).astype(int)

    pw0, n = _build_pairwise_matrix(levels)
    sums = {(0,) * (2 * m)}
    for row, approved in zip(levels, approvals):
        current = counts(2 * row)
        deltas = {tuple(counts(moved) - current) for moved in raises(row, approved, x)}
        sums = {tuple(np.add(s, d)) for s in sums for d in deltas}
    base = np.concatenate([pw0[x, :], pw0[:, x]])
    for s in sums:
        pw = pw0.copy()
        pw[x, :], pw[:, x] = np.split(base + np.array(s), 2)
        yield _majority_relation(pw, n, kind)


def test_vulnerable_profile_without_violation():
    """A profile can pass both bounds without admitting a violating raise."""
    ballots = ["acd|b", "abcd|", "abc|d", "|acdb", "dc|ab", "bcd|a", "dabc|", "dabc|"]
    levels = np.array([[3 - b.replace("|", "").index(ch) for ch in "abcd"] for b in ballots],
                      dtype=float)
    approvals = np.array([[ch in b.split("|")[0] for ch in "abcd"] for b in ballots])
    pw, n_active = _build_pairwise_matrix(levels)
    np.testing.assert_array_equal(pw, [[0, 7, 6, 4], [1, 0, 5, 3], [2, 3, 0, 5], [4, 5, 3, 0]])
    scores = _approval_scores(approvals)
    np.testing.assert_array_equal(scores, [5, 5, 7, 6])
    n_relations = 0
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(pw, n_active, kind)
        flt = vulnerability_filter(beats, scores)
        assert flt.winners == (D,)
        assert flt.witnesses == ((D, C, A),)  # vulnerable: x = d, z = c, y = a
        assert four_candidate_configuration_holds(beats, scores, D, C, A)
        for after in all_group_raise_relations(levels, approvals, D, kind):
            n_relations += 1
            assert D in _multiple_runoffs_core(after, scores)
    assert n_relations > 2

    # The same search finds a violation in a known counterexample.
    levels = np.array([[4, 3, 2, 1]] * 2 + [[2, 1, 4, 3], [3, 1, 4, 2]] + [[3, 2, 1, 4]] * 2,
                      dtype=float)
    approvals = np.array([[1, 1, 1, 0]] * 2 + [[0, 0, 1, 1], [0, 0, 1, 0]] + [[0, 0, 0, 1]] * 2,
                         dtype=bool)
    scores = _approval_scores(approvals)
    for kind in MAJORITY_KINDS:
        assert any(D not in _multiple_runoffs_core(after, scores)
                   for after in all_group_raise_relations(levels, approvals, D, kind))


def rank_monotonicity_counterexample(rule, levels, approvals, x, group_moves):
    """A raise of the elected x after which ``rule`` no longer elects x, or None.

    Tries every admissible single-voter raise, then the group raise in which
    voter i makes move ``group_moves[i]`` (an index into her moves).
    """
    candidate_moves = [raises(levels[i], approvals[i], x) for i in range(len(levels))]
    for i, moves in enumerate(candidate_moves):
        for moved in moves:
            new_levels = 2 * levels
            new_levels[i] = moved
            if x not in rule(new_levels, approvals):
                return new_levels
    new_levels = 2 * levels
    for i, k in group_moves.items():
        if candidate_moves[i]:
            new_levels[i] = candidate_moves[i][k % len(candidate_moves[i])]
    if x not in rule(new_levels, approvals):
        return new_levels
    return None


def rule_for(kind):
    return lambda levels, approvals: approval_multiple_runoffs_v2(levels, approvals, majority=kind)


@settings(max_examples=300, deadline=None)
@given(profiles(), st.data())
def test_majority_approval_m_and_r_are_rank_monotonic(profile, data):
    levels, approvals = profile
    n = levels.shape[0]
    for rule in (majority_approval_m_v2, majority_approval_r_v2):
        x = data.draw(st.sampled_from(rule(levels, approvals)))
        group = data.draw(st.dictionaries(st.integers(0, n - 1), st.integers(0, 20)))
        assert rank_monotonicity_counterexample(rule, levels, approvals, x, group) is None


# ---------------------------------------------------------------------------
# Approval-independent graph condition
# ---------------------------------------------------------------------------


def graph_condition_requires_cycle_and_unconnected_smith_set(beats):
    reach = _transitive_closure(beats)
    cyclic = bool(np.diag(reach).any())
    return cyclic and not strongly_connected(beats, _top_cycle(beats))


def test_graph_condition_nesting_exhaustive(four_candidate_cases):
    bound = {}
    for beats, _, flt in four_candidate_cases:
        key = beats.tobytes()
        if key not in bound:
            bound[key] = graph_condition(beats)
            if bound[key]:
                assert graph_condition_requires_cycle_and_unconnected_smith_set(beats)
        assert bound[key] or not flt.possibly_vulnerable
    assert any(bound.values())


@settings(max_examples=300, deadline=None)
@given(profiles(min_m=4, max_m=7))
def test_graph_condition_nesting_on_profiles(profile):
    levels, approvals = profile
    pw = _build_pairwise_matrix(levels)
    scores = _approval_scores(approvals)
    for kind in MAJORITY_KINDS:
        beats = _majority_relation(*pw, kind)
        bound = graph_condition(beats)
        if bound:
            assert graph_condition_requires_cycle_and_unconnected_smith_set(beats)
        assert bound or not vulnerability_filter(beats, scores).possibly_vulnerable
