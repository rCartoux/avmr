"""Deterministic voting rules operating on a cardinal utility matrix.

Every rule returns a sorted list[int] of ALL tied winner indices.
No random tie-breaking — ties are resolved by exhaustive exploration
of all possible outcomes.

For runoff rules, all possible pairs from tied candidates are explored,
and the union of all possible runoff winners is returned.

Inputs: rules take the cardinal matrix as given and use it both for
totals and for pairwise comparisons. Turning utilities into a specific
ballot format (e.g. integer 0-5 scores) is the caller's concern: pass the
ballot matrix instead of the utilities.

Abstention: a voter is non-abstaining iff they have at least one strict
preference (their utilities are not all equal). Pairwise counts and the
absolute majority denominator exclude fully indifferent rows. The standalone
approval and finalist helpers count the approval rows supplied to them;
remove abstentions before calling them, as the experiment driver does.

Majority relation: by default x beats y iff more than half of the
non-abstaining voters strictly prefer x to y (the absolute relation ≻_M). The AV–MR
rule also accepts the relative-majority variant rho(x, y) > rho(y, x).

Weights: approval voting, top-2
approval runoff, AV–MR, majority-approval_M and majority-approval_R accept
optional per-voter weights.

Performance: all voter-level computation is vectorized via NumPy.
Candidate-level graph algorithms (Smith set, majority upper set) operate
on the M×M majority relation and its transitive closure, avoiding repeated
N-voter scans.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

__all__ = [
    "approval_v2",
    "approval_top2_runoff_v2",
    "approval_multiple_runoffs_v2",
    "majority_approval_m_v2",
    "majority_approval_r_v2",
    # Approval-with-runoff family (Delemazure, Lang, Laslier, Sanver 2023)
    "pavr_v2",
    "ccavr_v2",
    "s_pavr_v2",
    "s_ccavr_v2",
    "s_phragmen_runoff_v2",
    "sav_runoff_v2",
    "enephr_droop_runoff_v2",
    "enephr_hare_runoff_v2",
]


# ---------------------------------------------------------------------------
# Voters, weights and numerical tolerance
# ---------------------------------------------------------------------------

_REL_TOL = 1e-12


def _tolerance(scale: float) -> float:
    """Absolute tolerance for comparing computed counts of magnitude ``scale``.

    Relative (1e-12 of the magnitude, never below 1e-12): integer counts one
    vote apart are never confused, while weighted or fractional sums that
    differ only by rounding error are treated as equal.
    """
    return _REL_TOL * max(1.0, abs(float(scale)))


def _non_abstaining_mask(raw: np.ndarray) -> np.ndarray:
    """Return the voters with at least one strict preference.

    A voter who gives every candidate the same utility (all zero, or all
    equal to the same positive value) expresses no preference between any two
    candidates and is treated as abstaining.
    """
    raw = np.asarray(raw)
    return raw.max(axis=1) > raw.min(axis=1)


def _check_weights(weights: np.ndarray, n_voters: int) -> np.ndarray:
    """Validate a per-voter weight vector and return it as floats."""
    w = np.asarray(weights, dtype=float)
    if w.shape != (n_voters,):
        raise ValueError(f"weights must have shape ({n_voters},), got {w.shape}")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("weights must be finite and non-negative")
    return w


def _approval_scores(
    approved_matrix: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """(Weighted) approval score of each candidate, as floats."""
    appr = np.asarray(approved_matrix, dtype=bool)
    if weights is None:
        return appr.sum(axis=0).astype(float)
    return _check_weights(weights, appr.shape[0]) @ appr.astype(float)


# ---------------------------------------------------------------------------
# Pairwise preference matrix and majority relation
# ---------------------------------------------------------------------------

def _build_pairwise_matrix(
    raw: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Build the M×M pairwise preference matrix and the majority denominator.

    pairwise[a, b] = (weighted) number of voters who strictly prefer a to b.
    n_active = (weighted) number of non-abstaining voters, i.e. voters with at
    least one strict preference (see ``_non_abstaining_mask``). Fully
    indifferent voters never strictly prefer one candidate to another, so
    they contribute nothing to ``pairwise`` either.

    Without weights the counts are integers (n_active is an int); with
    weights they are floats.
    """
    raw = np.asarray(raw)
    active = _non_abstaining_mask(raw)
    m = raw.shape[1]

    if weights is None:
        pairwise = np.zeros((m, m), dtype=int)
        for a in range(m):
            pairwise[a] = (raw[:, [a]] > raw).sum(axis=0)
        return pairwise, int(active.sum())

    w = _check_weights(weights, raw.shape[0])
    pairwise = np.zeros((m, m), dtype=float)
    for a in range(m):
        pairwise[a] = w @ (raw[:, [a]] > raw).astype(float)
    return pairwise, float(w[active].sum())


MAJORITY_KINDS = ("absolute", "relative")


def _majority_relation(
    pairwise: np.ndarray,
    n_active: float,
    majority: str = "absolute",
) -> np.ndarray:
    """Return the boolean majority relation ``beats[x, y]``.

    ``"absolute"`` (≻_M): x beats y iff more than half of the
    non-abstaining voters strictly prefer x to y.
    ``"relative"``: x beats y iff more voters strictly prefer x to y than y to
    x, i.e. rho(x, y) > rho(y, x); voters indifferent between x and y do not
    count.
    """
    pairwise = np.asarray(pairwise)
    tol = _tolerance(n_active)
    if majority == "absolute":
        beats = pairwise > n_active / 2 + tol
    elif majority == "relative":
        beats = pairwise > pairwise.T + tol
    else:
        raise ValueError(f"majority must be one of {MAJORITY_KINDS}, got {majority!r}")
    np.fill_diagonal(beats, False)
    return beats


# ---------------------------------------------------------------------------
# Graph algorithms on the majority relation
# ---------------------------------------------------------------------------

def _transitive_closure(relation: np.ndarray) -> np.ndarray:
    """Return ``reach[x, y]``: a path of positive length leads from x to y.

    Warshall's algorithm, O(M³) boolean operations. In particular
    ``reach[x, x]`` holds only when x lies on a cycle.
    """
    reach = np.array(relation, dtype=bool, copy=True)
    for k in range(reach.shape[0]):
        reach |= reach[:, k:k + 1] & reach[k:k + 1, :]
    return reach


def _top_cycle(beats: np.ndarray) -> list[int]:
    """Smith set of the asymmetric relation ``beats``.

    The smallest nonempty set whose members each beat every outside
    candidate (the full set when no proper subset qualifies). Computed as the
    candidates that reach every other candidate through steps x -> y with
    "y does not beat x"; no outside candidate can enter the Smith set that
    way, and every member reaches all others, otherwise the unreached
    candidates would form a smaller dominant set.
    """
    m = beats.shape[0]
    weak = ~np.asarray(beats, dtype=bool).T
    reach = _transitive_closure(weak) | np.eye(m, dtype=bool)
    return [x for x in range(m) if reach[x].all()]


def _majority_upper_set(beats: np.ndarray, reach: np.ndarray, target: int) -> list[int]:
    """U(target): candidates of D(target) with a beatpath back to each beater.

    ``reach`` must be the transitive closure of ``beats``. D(target) is the
    set of candidates with a beatpath to ``target``.
    """
    upper = []
    for x in np.flatnonzero(reach[:, target]):
        if np.all(~beats[:, x] | reach[x, :]):
            upper.append(int(x))
    return upper


def _multiple_runoffs_core(beats: np.ndarray, scores: np.ndarray) -> list[int]:
    """Multiple runoffs for an input score φ and a precomputed relation.

    For each φ-winner p (all ties explored): p wins if U(p) is empty,
    otherwise the φ-winners within U(p) win. Returns the union over the
    tied φ-winners. When every score is zero, all candidates are tied
    φ-winners.
    """
    scores = np.asarray(scores, dtype=float)
    reach = _transitive_closure(beats)
    winners: set[int] = set()
    for p in _find_max_tied(scores):
        upper = _majority_upper_set(beats, reach, p)
        if not upper:
            winners.add(int(p))
        else:
            winners.update(upper[i] for i in _find_max_tied(scores[upper]))
    return sorted(winners)


def _compute_smith_set_pw(pairwise: np.ndarray, n: float) -> list[int]:
    """Smith set of the absolute-majority relation ≻_M."""
    return _top_cycle(_majority_relation(pairwise, n, "absolute"))


# ---------------------------------------------------------------------------
# Vectorized voter-level helpers
# ---------------------------------------------------------------------------

def _is_score_tied(values: np.ndarray | float, target: float) -> np.ndarray | bool:
    """Compare computed scores up to rounding error (see ``_tolerance``).

    The tolerance is 1e-12 relative to the target (absolute 1e-12 below 1),
    so scores one vote apart are never tied, while weighted or fractional
    sums that differ only by floating-point noise are.
    """
    return np.less_equal(np.abs(np.asarray(values) - target), _tolerance(target))


def _find_max_tied(scores: np.ndarray) -> list[int]:
    """Return indices of candidates tied for the maximum score."""
    max_score = np.max(scores)
    return sorted(np.where(_is_score_tied(scores, max_score))[0].tolist())


def _pairwise_runoff_winner_pw(pairwise: np.ndarray, a: int, b: int) -> list[int]:
    """Deterministic pairwise runoff using precomputed pairwise matrix.

    The finalist preferred by more voters wins; equal counts (up to rounding
    error for weighted counts) return both finalists.
    """
    prefer_a = float(pairwise[a, b])
    prefer_b = float(pairwise[b, a])
    if _is_score_tied(prefer_a, prefer_b):
        return sorted([a, b])
    return [a] if prefer_a > prefer_b else [b]


def _top2_runoff_all_outcomes_pw(
    pairwise: np.ndarray,
    scores: np.ndarray,
) -> list[int]:
    """Exhaustive top-2 runoff exploration using precomputed pairwise matrix."""
    top_candidates = _find_max_tied(scores)

    if len(top_candidates) > 2:
        winners: set[int] = set()
        for a, b in combinations(top_candidates, 2):
            winners.update(_pairwise_runoff_winner_pw(pairwise, a, b))
        return sorted(winners)

    if len(top_candidates) == 2:
        return _pairwise_runoff_winner_pw(pairwise, top_candidates[0], top_candidates[1])

    # Exactly 1 leader
    leader = top_candidates[0]
    remaining_scores = scores.copy()
    remaining_scores[leader] = -np.inf
    second_max = np.max(remaining_scores)

    if second_max == -np.inf:
        return [leader]

    second_candidates = sorted(
        np.where(_is_score_tied(scores, second_max))[0].tolist()
    )
    second_candidates = [c for c in second_candidates if c != leader]

    if not second_candidates:
        return [leader]

    if len(second_candidates) == 1:
        return _pairwise_runoff_winner_pw(pairwise, leader, second_candidates[0])

    winners_set: set[int] = set()
    for challenger in second_candidates:
        winners_set.update(_pairwise_runoff_winner_pw(pairwise, leader, challenger))
    return sorted(winners_set)


# ---------------------------------------------------------------------------
# Public voting rules
# ---------------------------------------------------------------------------

def approval_v2(
    approved_matrix: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> list[int]:
    """Approval voting: candidate(s) with the most (weighted) approvals win."""
    return _find_max_tied(_approval_scores(approved_matrix, weights))


def approval_top2_runoff_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    weights: np.ndarray | None = None,
) -> list[int]:
    """Approval with top-2 pairwise runoff, all ties explored.

    Top-2 determined by approval counts (from approved_matrix). The runoff
    is won by the finalist strictly preferred by more voters (raw
    utilities); a tie keeps both finalists.

    With ``weights``, approval scores and runoff counts are weighted. A
    precomputed ``_pw`` must then come from ``_build_pairwise_matrix(raw,
    weights)``.
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw, weights)
    return _top2_runoff_all_outcomes_pw(pw, _approval_scores(approved_matrix, weights))


def approval_multiple_runoffs_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    weights: np.ndarray | None = None,
    majority: str = "absolute",
) -> list[int]:
    """Approval voting with multiple runoffs on rankings encoded by ``raw``.

    For each approval winner p (all ties explored):
    1. If U(p) is empty (p is majority-undefeated), p is a winner.
    2. Otherwise, the most approved candidates of U(p) are winners.
    Returns the union over the tied approval winners.

    Args:
        raw: (N, M) raw utility matrix; ties encode indifference.
        approved_matrix: (N, M) boolean matrix of per-voter approvals.
        _pw: optional precomputed ``_build_pairwise_matrix(raw, weights)``.
        weights: optional (N,) non-negative voter weights.
        majority: ``"absolute"`` (more than half of the
            non-abstaining voters) or ``"relative"`` (rho(x, y) > rho(y, x)).
    """
    pw, n_active = _pw if _pw is not None else _build_pairwise_matrix(raw, weights)
    beats = _majority_relation(pw, n_active, majority)
    return _multiple_runoffs_core(beats, _approval_scores(approved_matrix, weights))


def _majority_approval(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None,
    weights: np.ndarray | None,
    majority: str,
) -> list[int]:
    """Most approved members of the Smith set of the ``majority`` relation."""
    pw, n_active = _pw if _pw is not None else _build_pairwise_matrix(raw, weights)
    smith = _top_cycle(_majority_relation(pw, n_active, majority))
    scores = _approval_scores(approved_matrix, weights)[smith]
    return sorted(smith[i] for i in _find_max_tied(scores))


def majority_approval_r_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    weights: np.ndarray | None = None,
) -> list[int]:
    """Majority-approval_R: the majority-approval rule of Barokas (2022).

    Elects the most approved candidates within the top cycle of the weak
    relation rho(x, y) >= rho(y, x), i.e. the Smith set S_R of the
    relative-majority relation ≻_R: rho(x, y) > rho(y, x).

    Args:
        raw: (N, M) raw utility matrix; ties encode indifference.
        approved_matrix: (N, M) boolean matrix of per-voter approvals.
        _pw: optional precomputed ``_build_pairwise_matrix(raw, weights)``.
        weights: optional (N,) non-negative voter weights.
    """
    return _majority_approval(raw, approved_matrix, _pw, weights, "relative")


def majority_approval_m_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    weights: np.ndarray | None = None,
) -> list[int]:
    """Majority-approval_M: Barokas's rule with the absolute-majority relation.

    Elects the most approved candidates within the Smith set S of ≻_M (more
    than half of the non-abstaining voters strictly prefer x to y). Coincides
    with :func:`majority_approval_r_v2` when every voter submits a strict
    order.

    Args:
        raw: (N, M) utility matrix; ties encode indifference.
        approved_matrix: (N, M) boolean matrix of per-voter approvals.
        _pw: optional precomputed ``_build_pairwise_matrix(raw, weights)``.
        weights: optional (N,) non-negative voter weights.
    """
    return _majority_approval(raw, approved_matrix, _pw, weights, "absolute")


# ---------------------------------------------------------------------------
# Approval-with-runoff family helpers
# (Delemazure, Lang, Laslier, Sanver 2023, "Approval with Runoff")
# ---------------------------------------------------------------------------


def _build_approval_pair_count(approved_matrix: np.ndarray) -> np.ndarray:
    """Build M×M matrix of joint approval counts.

    pair_count[a, b] = number of voters approving BOTH a and b.
    Diagonal pair_count[a, a] = S_V(a) (single approval count).

    The product is taken in float64, which uses BLAS (an int64 product does
    not) and is exact: every entry is an integer count below 2**53.
    """
    appr = np.asarray(approved_matrix, dtype=np.float64)
    return np.rint(appr.T @ appr).astype(np.int64)  # (M, M)


def _approval_winners_from_scores(s: np.ndarray) -> list[int]:
    """All candidates tied for the highest (integer) approval score ``s``.

    If no candidate has any approval, returns all candidates, so that the
    sequential rules degenerate gracefully (every candidate is a possible
    "approval winner").
    """
    max_s = int(s.max())
    if max_s == 0:
        return list(range(len(s)))
    return sorted(np.where(s == max_s)[0].tolist())


def _runoff_union_over_pairs(
    pairwise: np.ndarray,
    pairs: list[tuple[int, int]],
) -> list[int]:
    """Run majority runoff on every pair in `pairs`, return union of winners.

    Each pair is resolved via the precomputed pairwise matrix; ties on a single
    pair contribute both candidates.
    """
    winners: set[int] = set()
    for a, b in pairs:
        winners.update(_pairwise_runoff_winner_pw(pairwise, a, b))
    return sorted(winners)


def _alpha_av_finalist_pairs(
    approved_matrix: np.ndarray,
    alpha: float,
    pair_count: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Enumerate all argmax pairs for an α-AV rule (joint optimization).

    Score of pair {x, y}: S_V(x) + S_V(y) − α · S_V(xy).
    Returns ALL tied-maximum unordered pairs. ``pair_count``: optional
    precomputed :func:`_build_approval_pair_count` of ``approved_matrix``.
    """
    if pair_count is None:
        pair_count = _build_approval_pair_count(approved_matrix)  # (M, M)
    s = np.diag(pair_count).astype(float)  # (M,) approval scores
    m = pair_count.shape[0]

    if m < 2:
        return []

    # Build M×M pair-score matrix (symmetric, ignore diagonal)
    score = s[:, None] + s[None, :] - alpha * pair_count.astype(float)
    # Mask diagonal so x = y is never picked
    np.fill_diagonal(score, -np.inf)

    max_score = score.max()
    if not np.isfinite(max_score):
        return []

    # All (x, y) with x < y achieving max_score
    pairs: list[tuple[int, int]] = []
    iu = np.triu_indices(m, k=1)
    upper_scores = score[iu]
    tied_idx = np.where(_is_score_tied(upper_scores, max_score))[0]
    for k in tied_idx:
        pairs.append((int(iu[0][k]), int(iu[1][k])))
    return pairs



def _seq_av_finalist_pairs(
    approved_matrix: np.ndarray,
    alpha: float,
    pair_count: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Enumerate finalist pairs for α-seqAV rules.

    First finalist x1: any approval winner.
    Second finalist x2: maximizes S_V(x2) − α · S_V(x1, x2) among x ≠ x1.
    Both rounds explore all ties; the result is the union of all (x1, x2) pairs.
    ``pair_count``: optional precomputed :func:`_build_approval_pair_count`.
    """
    if pair_count is None:
        pair_count = _build_approval_pair_count(approved_matrix)
    s = np.diag(pair_count).astype(float)
    m = pair_count.shape[0]

    pairs: set[tuple[int, int]] = set()
    for x1 in _approval_winners_from_scores(np.diag(pair_count)):
        # f(x2) = S_V(x2) − α · S_V(x1, x2) for x2 ≠ x1
        scores = s - alpha * pair_count[x1].astype(float)
        scores[x1] = -np.inf
        max_score = scores.max()
        if not np.isfinite(max_score):
            continue
        for x2 in np.where(_is_score_tied(scores, max_score))[0].tolist():
            a, b = sorted((int(x1), int(x2)))
            pairs.add((a, b))
    return sorted(pairs)


def _enephr_finalist_pairs(
    approved_matrix: np.ndarray,
    quota: float,
    pair_count: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Enumerate finalist pairs for the Eneström–Phragmén rule.

    First finalist x1: any approval winner. If S_V(x1) = 0, use multiplier 1.
    Second finalist x2 maximizes:
        S_V(x2) − min(1, Q / S_V(x1)) · S_V(x1, x2),  for x ≠ x1.
    ``pair_count``: optional precomputed :func:`_build_approval_pair_count`.
    """
    if pair_count is None:
        pair_count = _build_approval_pair_count(approved_matrix)
    s = np.diag(pair_count).astype(float)
    m = pair_count.shape[0]

    pairs: set[tuple[int, int]] = set()
    for x1 in _approval_winners_from_scores(np.diag(pair_count)):
        s_x1 = s[x1]
        if s_x1 <= 0:
            # No approvals at all: degenerate; treat as α = 1 so we still pick something
            alpha = 1.0
        else:
            alpha = min(1.0, quota / s_x1)
        scores = s - alpha * pair_count[x1].astype(float)
        scores[x1] = -np.inf
        max_score = scores.max()
        if not np.isfinite(max_score):
            continue
        for x2 in np.where(_is_score_tied(scores, max_score))[0].tolist():
            a, b = sorted((int(x1), int(x2)))
            pairs.add((a, b))
    return sorted(pairs)


def _s_phragmen_finalist_pairs(
    approved_matrix: np.ndarray,
    pair_count: np.ndarray | None = None,
) -> list[tuple[int, int]]:
    """Enumerate finalist pairs for Sequential Phragmén.

    First finalist x1: any approval winner.
    Second finalist x2 minimizes (1 + S_V(x1, x2) / S_V(x1)) / S_V(x2)
    among x2 ≠ x1 with S_V(x2) > 0.

    If x2 has S_V(x2) = 0 the load is infinite, so it cannot be selected
    while any positive-approval candidate remains. If every second finalist
    has infinite load or S_V(x1) = 0, allow every candidate except x1.
    ``pair_count``: optional precomputed
    :func:`_build_approval_pair_count`.
    """
    if pair_count is None:
        pair_count = _build_approval_pair_count(approved_matrix)
    s = np.diag(pair_count).astype(float)
    m = pair_count.shape[0]

    pairs: set[tuple[int, int]] = set()
    for x1 in _approval_winners_from_scores(np.diag(pair_count)):
        s_x1 = s[x1]
        if s_x1 <= 0:
            # No voter approved x1: the formula is undefined. Fall back to MAV
            # behaviour by selecting all other candidates as possible seconds.
            for x2 in range(m):
                if x2 == x1:
                    continue
                a, b = sorted((int(x1), int(x2)))
                pairs.add((a, b))
            continue

        # load(x2) = (1 + S_V(x1, x2) / S_V(x1)) / S_V(x2)
        with np.errstate(divide="ignore", invalid="ignore"):
            load = (1.0 + pair_count[x1].astype(float) / s_x1) / s
        load[x1] = np.inf
        # Candidates with S_V = 0 give load = inf; they are never selected
        # unless every other candidate has zero approval too.
        load = np.where(s > 0, load, np.inf)

        min_load = load.min()
        if not np.isfinite(min_load):
            # Every x2 has zero approval — fall back to picking everyone.
            for x2 in range(m):
                if x2 == x1:
                    continue
                a, b = sorted((int(x1), int(x2)))
                pairs.add((a, b))
            continue

        for x2 in np.where(_is_score_tied(load, min_load))[0].tolist():
            a, b = sorted((int(x1), int(x2)))
            pairs.add((a, b))
    return sorted(pairs)


def _sav_finalist_pairs(approved_matrix: np.ndarray) -> list[tuple[int, int]]:
    """Enumerate finalist pairs for split approval with runoff.

    Each voter contributes 1/|A_i| to each candidate they approve; an empty
    approval set contributes zero.
    The two finalists are the top-2 by split score; ties at top-1 or top-2
    are explored exhaustively (top-2 tie semantics match
    `_top2_runoff_all_outcomes_pw`, but here we only return the pair set, not
    the runoff result).
    """
    appr = approved_matrix.astype(bool)
    sizes = appr.sum(axis=1)  # (N,)
    weights = np.where(sizes > 0, 1.0 / np.maximum(sizes, 1), 0.0)  # (N,)
    split_score = (appr.astype(float) * weights[:, None]).sum(axis=0)  # (M,)

    m = split_score.shape[0]
    if m < 2:
        return []

    # Top-1 (with ties)
    max_score = split_score.max()
    top1 = sorted(np.where(_is_score_tied(split_score, max_score))[0].tolist())

    pairs: set[tuple[int, int]] = set()
    if len(top1) >= 2:
        for a, b in combinations(top1, 2):
            pairs.add((int(a), int(b)))
        return sorted(pairs)

    # Exactly one top candidate; find second with ties
    leader = top1[0]
    rest = split_score.copy()
    rest[leader] = -np.inf
    second_max = rest.max()
    if not np.isfinite(second_max):
        return []
    seconds = sorted(np.where(_is_score_tied(split_score, second_max) & (np.arange(m) != leader))[0].tolist())
    for s2 in seconds:
        a, b = sorted((int(leader), int(s2)))
        pairs.add((a, b))
    return sorted(pairs)


# ---------------------------------------------------------------------------
# Public approval-with-runoff rules
# ---------------------------------------------------------------------------
#
# The rules whose first round uses joint approval counts accept an optional
# ``_pc``, the precomputed ``_build_approval_pair_count(approved_matrix)``, so
# that a caller running several of them on one profile computes it once.


def pavr_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """PAVR — Proportional Approval Voting with runoff (α-AV, α = 1/2).

    First round: pick the pair maximising S_V(x1) + S_V(x2) − ½ · S_V(x1, x2).
    Second round: pairwise majority on raw utilities. All ties explored.
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _alpha_av_finalist_pairs(approved_matrix, alpha=0.5, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def ccavr_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """CCAVR — Approval Chamberlin–Courant with runoff (α-AV, α = 1).

    First round: pick the pair maximising S_V(x1) + S_V(x2) − S_V(x1, x2).
    Second round: pairwise majority. All ties explored.
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _alpha_av_finalist_pairs(approved_matrix, alpha=1.0, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def s_pavr_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """S-PAVR — Sequential Proportional Approval Voting with runoff (α = ½).

    First finalist: any approval winner.
    Second finalist: maximises S_V(x2) − ½ · S_V(x1, x2).
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _seq_av_finalist_pairs(approved_matrix, alpha=0.5, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def s_ccavr_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """S-CCAVR — Sequential Approval Chamberlin–Courant with runoff (α = 1).

    First finalist: any approval winner.
    Second finalist: maximises S_V(x2) − S_V(x1, x2).
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _seq_av_finalist_pairs(approved_matrix, alpha=1.0, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def s_phragmen_runoff_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """S-PhrR — Sequential Phragmén with runoff.

    First finalist: any approval winner.
    Second finalist: minimises (1 + S_V(x1, x2) / S_V(x1)) / S_V(x2).
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _s_phragmen_finalist_pairs(approved_matrix, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def sav_runoff_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
) -> list[int]:
    """SAVR — split approval voting with runoff.

    Each voter splits 1 unit of weight equally over their approved set;
    the top-2 split-score candidates go to runoff. All ties explored.
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    pairs = _sav_finalist_pairs(approved_matrix)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def enephr_droop_runoff_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """EnePhrR with Droop quota Q = n / (k + 1) = n / 3 (k = 2).

    First finalist: any approval winner.
    Second finalist: maximises S_V(x2) − min(1, Q / S_V(x1)) · S_V(x1, x2).
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    n = approved_matrix.shape[0]
    quota = n / 3.0
    pairs = _enephr_finalist_pairs(approved_matrix, quota=quota, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)


def enephr_hare_runoff_v2(
    raw: np.ndarray,
    approved_matrix: np.ndarray,
    _pw: tuple[np.ndarray, float] | None = None,
    *,
    _pc: np.ndarray | None = None,
) -> list[int]:
    """EnePhrR with Hare quota Q = n / k = n / 2 (k = 2).

    First finalist: any approval winner.
    Second finalist: maximises S_V(x2) − min(1, Q / S_V(x1)) · S_V(x1, x2).
    """
    pw, _ = _pw if _pw is not None else _build_pairwise_matrix(raw)
    n = approved_matrix.shape[0]
    quota = n / 2.0
    pairs = _enephr_finalist_pairs(approved_matrix, quota=quota, pair_count=_pc)
    if not pairs:
        return list(range(raw.shape[1]))
    return _runoff_union_over_pairs(pw, pairs)
