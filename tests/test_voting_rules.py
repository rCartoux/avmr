"""Deterministic checks for pairwise, finalist, and AVMR algorithms."""

from itertools import combinations

import hypothesis.extra.numpy as npst
import hypothesis.strategies as st
import numpy as np
from hypothesis import given, settings

from src.voting_rules_v2 import (
    MAJORITY_KINDS,
    _alpha_av_finalist_pairs,
    _build_pairwise_matrix,
    _compute_smith_set_pw,
    _enephr_finalist_pairs,
    _find_max_tied,
    _majority_relation,
    _pairwise_runoff_winner_pw,
    _s_phragmen_finalist_pairs,
    _sav_finalist_pairs,
    _runoff_union_over_pairs,
    _seq_av_finalist_pairs,
    _top2_runoff_all_outcomes_pw,
    _top_cycle,
    approval_multiple_runoffs_v2,
    approval_top2_runoff_v2,
    approval_v2,
    ccavr_v2,
    enephr_droop_runoff_v2,
    enephr_hare_runoff_v2,
    majority_approval_m_v2,
    majority_approval_r_v2,
    pavr_v2,
    s_ccavr_v2,
    s_pavr_v2,
    s_phragmen_runoff_v2,
    sav_runoff_v2,
)


def test_large_integer_scores_one_vote_apart_are_not_tied():
    assert _find_max_tied(np.array([100_000.0, 99_999.0])) == [0]


def _profile(candidates: str, ballots: list[tuple[int, str]]):
    """Build (raw, approvals) from a compact weak-order ballot notation.

    ``"(ab)c|d"`` means a ~ b > c > d with {a, b, c} approved. Candidates not
    listed form a last class, tied below all listed ones and not approved.
    """
    m = len(candidates)
    rows, appr_rows = [], []
    for count, ballot in ballots:
        classes, approved_classes, group, in_group = [], None, "", False
        for ch in ballot:
            if ch == "(":
                in_group, group = True, ""
            elif ch == ")":
                classes.append(group)
                in_group = False
            elif ch == "|":
                approved_classes = len(classes)
            elif in_group:
                group += ch
            else:
                classes.append(ch)
        utility = np.zeros(m)
        approved = np.zeros(m, dtype=bool)
        for rank, cls in enumerate(classes):
            for c in cls:
                utility[candidates.index(c)] = len(classes) - rank
                approved[candidates.index(c)] = rank < approved_classes
        rows += [utility] * count
        appr_rows += [approved] * count
    return np.array(rows), np.array(appr_rows)


def test_majority_beats_requires_more_than_half_of_voters():
    # 5 voters prefer a to b, 4 prefer b to a, and the
    # 2 c-voters are indifferent between a and b but not fully indifferent,
    # so n* = 11. a wins the a-b runoff 5-4 but does not majority-beat b.
    raw, _ = _profile("abc", [(3, "a|"), (2, "ab|"), (2, "c|"), (4, "b|")])
    pairwise, n_active = _build_pairwise_matrix(raw)

    assert pairwise[0, 1] == 5 and pairwise[1, 0] == 4
    assert n_active == 11
    beats = _majority_relation(pairwise, n_active, "absolute")
    assert not beats[0, 1] and not beats[1, 0]
    assert _pairwise_runoff_winner_pw(pairwise, 0, 1) == [0]
    assert len(_compute_smith_set_pw(pairwise, n_active)) > 1  # no Condorcet winner


def test_fully_indifferent_voters_abstain_from_the_majority_denominator():
    # The three "(ab)|" voters give a and b the same positive utility.
    # They abstain: n* = 7, so a's 4-3 edge is a strict majority.
    raw, approvals = _profile("ab", [(4, "ab|"), (3, "b|a"), (3, "(ab)|")])
    pairwise, n_active = _build_pairwise_matrix(raw)

    assert n_active == 7
    assert _majority_relation(pairwise, n_active, "absolute")[0, 1]
    assert approval_v2(approvals) == [1]
    assert approval_multiple_runoffs_v2(raw, approvals) == [0]


def test_top_two_runoff_explores_all_second_place_ties():
    pairwise = np.array([
        [0, 2, 3],
        [4, 0, 0],
        [1, 0, 0],
    ])
    scores = np.array([10.0, 8.0, 8.0])

    # Candidate 0 loses to challenger 1 but beats challenger 2.
    assert _top2_runoff_all_outcomes_pw(pairwise, scores) == [0, 1]


def test_avr_first_round_pair_selection():
    approvals = np.array([
        [True, True, False],
        [True, False, False],
        [False, True, True],
        [False, False, True],
    ])

    assert _alpha_av_finalist_pairs(approvals, alpha=0.5) == [(0, 2)]
    assert _alpha_av_finalist_pairs(approvals, alpha=1.0) == [(0, 2)]
    expected_sequential = [(0, 1), (0, 2), (1, 2)]
    assert _seq_av_finalist_pairs(approvals, alpha=0.5) == expected_sequential
    assert _seq_av_finalist_pairs(approvals, alpha=1.0) == expected_sequential
    assert _enephr_finalist_pairs(approvals, quota=4 / 3) == expected_sequential
    assert _enephr_finalist_pairs(approvals, quota=2) == expected_sequential
    assert _s_phragmen_finalist_pairs(approvals) == expected_sequential
    assert _sav_finalist_pairs(approvals) == [(0, 2)]


def test_zero_approvals_allow_every_two_finalist_pair():
    raw, approvals = _profile("abcd", [(1, "|abcd"), (1, "|bcad"), (1, "|cabd")])
    pw, _ = _build_pairwise_matrix(raw)
    # Each of a, b and c can win some pair; d loses every pair.
    expected = _runoff_union_over_pairs(pw, list(combinations(range(4), 2)))
    assert expected == [0, 1, 2]
    for rule in (approval_top2_runoff_v2, pavr_v2, ccavr_v2, s_pavr_v2, s_ccavr_v2,
                 s_phragmen_runoff_v2, enephr_droop_runoff_v2, enephr_hare_runoff_v2,
                 sav_runoff_v2):
        assert rule(raw, approvals) == expected


def test_avmr_only_considers_beatpaths_into_each_tied_approval_leader():
    for c_ballot, av_winners, avmr_winners in (
        ("|cab", [1], [0]),           # c is shielded but cannot reach b
        ("c|ab", [1, 2], [0, 2]),    # c wins only in its own scenario
    ):
        raw, approvals = _profile("abc", [(2, "|abc"), (1, "ab|c"), (1, c_ballot), (2, "cb|a")])
        assert approval_v2(approvals) == av_winners
        for kind in MAJORITY_KINDS:
            assert approval_multiple_runoffs_v2(raw, approvals, majority=kind) == avmr_winners


def test_avmr_keeps_approval_winner_without_absolute_majority_defeat():
    # b is the approval winner; a beats every rival by a
    # plurality but not by a strict majority of n* = 11, so AV-MR keeps b.
    # The relative-majority variant and majority-approval_R (Barokas's rule)
    # elect a instead; ≻_M has no arc, so majority-approval_M keeps b.
    raw, approvals = _profile("abc", [(3, "a|"), (2, "ab|"), (2, "c|"), (4, "b|")])

    assert approval_multiple_runoffs_v2(raw, approvals) == [1]
    assert approval_multiple_runoffs_v2(raw, approvals, majority="relative") == [0]
    assert majority_approval_r_v2(raw, approvals) == [0]
    assert majority_approval_m_v2(raw, approvals) == [1]


def test_avmr_and_majority_approval_on_small_profiles():
    # The approval winner a is beaten; AV-MR elects b.
    raw, appr = _profile("abc", [(4, "a|bc"), (3, "b|ca"), (2, "c|ba")])
    assert approval_multiple_runoffs_v2(raw, appr) == [1]
    # Adding c makes AV-MR switch from a to b, a failure of IIA.
    raw, appr = _profile("ab", [(2, "a|b"), (1, "b|a"), (1, "|ba")])
    assert approval_multiple_runoffs_v2(raw, appr) == [0]
    raw, appr = _profile("abc", [(1, "a|bc"), (1, "ca|b"), (1, "b|ca"), (1, "|bca")])
    assert approval_multiple_runoffs_v2(raw, appr) == [1]
    # c is the Condorcet winner.
    raw, appr = _profile("abc", [(4, "a|cb"), (3, "b|ca"), (2, "ca|b")])
    assert approval_multiple_runoffs_v2(raw, appr) == [2]
    assert majority_approval_r_v2(raw, appr) == [2]
    # AV-MR elects b; relative majority-approval elects a.
    raw, appr = _profile("abc", [(4, "a|"), (3, "b|"), (3, "c|b")])
    assert approval_multiple_runoffs_v2(raw, appr) == [1]
    assert majority_approval_r_v2(raw, appr) == [0]
    # The Smith set of ≻_M can contain an acyclically defeated b.
    raw, _ = _profile("abc", [(2, "abc|"), (2, "cab|")])
    pairwise, n_active = _build_pairwise_matrix(raw)
    assert _compute_smith_set_pw(pairwise, n_active) == [0, 1, 2]


def test_integer_weights_match_replicated_voters():
    ballots = [(4, "a|bc"), (3, "b|ca"), (2, "c|ba"), (1, "(ab)c|")]
    raw, appr = _profile("abc", ballots)
    once_raw, once_appr = _profile("abc", [(1, b) for _, b in ballots])
    weights = np.array([c for c, _ in ballots], dtype=float)

    pw_rep, n_rep = _build_pairwise_matrix(raw)
    pw_w, n_w = _build_pairwise_matrix(once_raw, weights)
    np.testing.assert_allclose(pw_w, pw_rep)
    assert n_w == n_rep
    assert approval_v2(once_appr, weights=weights) == approval_v2(appr)
    for majority in MAJORITY_KINDS:
        assert (approval_multiple_runoffs_v2(once_raw, once_appr, weights=weights, majority=majority)
                == approval_multiple_runoffs_v2(raw, appr, majority=majority))
    assert (approval_top2_runoff_v2(once_raw, once_appr, weights=weights)
            == approval_top2_runoff_v2(raw, appr))
    for rule in (majority_approval_m_v2, majority_approval_r_v2):
        assert rule(once_raw, once_appr, weights=weights) == rule(raw, appr)


def _brute_force_smith(beats: np.ndarray) -> list[int]:
    m = beats.shape[0]
    for size in range(1, m + 1):
        for subset in combinations(range(m), size):
            outside = [y for y in range(m) if y not in subset]
            if all(beats[s, y] for s in subset for y in outside):
                return list(subset)
    return list(range(m))


@given(st.data(), st.integers(min_value=1, max_value=6))
@settings(max_examples=300, deadline=None)
def test_top_cycle_is_the_smallest_dominant_set(data, m):
    flags = data.draw(npst.arrays(dtype=bool, shape=(m, m)))
    beats = np.triu(flags, k=1)
    orientation = data.draw(npst.arrays(dtype=bool, shape=(m, m)))
    # Asymmetric relation: each pair has at most one arc, in a random direction.
    beats = np.where(np.triu(orientation, k=1), beats, False) | np.where(
        np.triu(orientation, k=1), False, beats
    ).T
    assert _top_cycle(beats) == _brute_force_smith(beats)


# ---------------------------------------------------------------------------
# Joint approval counts: float64 product and the precomputed ``_pc``
# ---------------------------------------------------------------------------


def test_pair_count_float_product_is_exact():
    from src.voting_rules_v2 import _build_approval_pair_count

    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (7, 3), (1000, 12), (20000, 20)]:
        appr = rng.random((n, m)) < rng.random()
        reference = appr.astype(np.int64).T @ appr.astype(np.int64)
        result = _build_approval_pair_count(appr)
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, reference)


@settings(max_examples=200, deadline=None)
@given(st.integers(2, 7).flatmap(lambda m: st.tuples(
    npst.arrays(np.int64, st.tuples(st.integers(1, 12), st.just(m)), elements=st.integers(0, 3)),
    st.integers(0, 4))))
def test_precomputed_pair_count_does_not_change_the_runoff_rules(case):
    from src.voting_rules_v2 import (
        _build_approval_pair_count, ccavr_v2, enephr_droop_runoff_v2, enephr_hare_runoff_v2,
        pavr_v2, s_ccavr_v2, s_pavr_v2, s_phragmen_runoff_v2,
    )

    levels, cut = case
    levels = levels.astype(float)
    approvals = levels >= cut
    pw = _build_pairwise_matrix(levels)
    pc = _build_approval_pair_count(approvals)
    for rule in (pavr_v2, ccavr_v2, s_pavr_v2, s_ccavr_v2, s_phragmen_runoff_v2,
                 enephr_droop_runoff_v2, enephr_hare_runoff_v2):
        assert rule(levels, approvals, pw, _pc=pc) == rule(levels, approvals, pw)
