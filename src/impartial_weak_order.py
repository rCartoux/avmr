"""Impartial Weak Order Approval Culture — utility profile generator.

Generates n-voter, m-candidate weak-preference approval profiles
under the Impartial Weak Order model:

1. Each voter draws a weak order uniformly at random from the set of all
   weak orders (ordered partitions) of the m candidates.
2. Utility levels are drawn from U(0,1) and sorted to be compatible with
   the weak order (higher classes get strictly higher utility; ties within
   a class are exact).
3. Each voter's approval threshold is t = tau * sum_c u(c), for a required
   parameter tau >= 0 (Ebadian et al. style): the voter approves the
    candidates whose utility is at least tau times her total utility (tau = 1/m:
   the candidates at or above the voter's average utility).
4. The approval set is {c : u(c) >= t}.

The generator is neutral with respect to candidate labels and preserves
exact uniformity over weak orders (via the Fubini number distribution).
:func:`generate_impartial_weak_order_utilities` draws steps 1-2 only, for
callers that set their own thresholds.

Bloc allocation is shared with the strict-order generator in
:mod:`src.weak_order_common`.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from src.weak_order_common import mixture_profile_with_blocs


# ---------------------------------------------------------------------------
# Combinatorial helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def stirling2(n: int, k: int) -> int:
    """Stirling number of the second kind S(n, k).

    S(n, k) counts the number of ways to partition a set of n elements
    into exactly k non-empty subsets.
    """
    if n == 0 and k == 0:
        return 1
    if n == 0 or k == 0:
        return 0
    if k == 1 or k == n:
        return 1
    return k * stirling2(n - 1, k) + stirling2(n - 1, k - 1)


@lru_cache(maxsize=64)
def fubini_number(m: int) -> int:
    """Compute the m-th ordered Bell (Fubini) number F_m.

    F_m = sum_{k=1}^{m} k! * S(m, k)

    This is the total number of weak orders on m candidates.
    """
    return sum(math.factorial(k) * stirling2(m, k) for k in range(1, m + 1))


def _class_count_probabilities(m: int) -> np.ndarray:
    """Return P(k) = k! * S(m,k) / F_m for k = 1, ..., m.

    The returned array has length m, where index i corresponds to k = i + 1.
    """
    fm = fubini_number(m)
    probs = np.array(
        [math.factorial(k) * stirling2(m, k) / fm for k in range(1, m + 1)],
        dtype=np.float64,
    )
    # Normalise to handle any floating-point drift
    probs /= probs.sum()
    return probs


# ---------------------------------------------------------------------------
# Weak order generation, vectorized over voters
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _new_block_probabilities(m: int, k: int) -> np.ndarray:
    """Restricted-growth-string step probabilities for a uniform set partition.

    A partition of {0, ..., m-1} into k blocks is the sequence of block
    labels a[0] = 0, a[i] <= max(a[:i]) + 1, with k distinct labels. Element
    i (i >= 1) opens a new block, given b blocks already open, with
    probability ``p[i, b]``; otherwise it joins one of the b open blocks
    uniformly. Sampling the labels in sequence with these probabilities draws
    each of the S(m, k) partitions with equal probability.

    ``C[r][b]`` counts the completions of a prefix with b open blocks and r
    elements left that end with exactly k blocks (exact integers).
    """
    C = [[0] * (k + 2) for _ in range(m)]
    C[0][k] = 1
    for r in range(1, m):
        for b in range(1, k + 1):
            C[r][b] = b * C[r - 1][b] + (C[r - 1][b + 1] if b < k else 0)
    p = np.zeros((m, k + 1))
    for i in range(1, m):
        r = m - 1 - i  # elements left after element i
        for b in range(1, k + 1):
            total = b * C[r][b] + C[r][b + 1]
            p[i, b] = C[r][b + 1] / total if total else 0.0
    return p


def _sample_weak_orders(n: int, m: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Draw n weak orders on m candidates, independently and uniformly
    among the F_m weak orders.

    For each voter: the number of classes k has probability k! S(m, k) / F_m;
    the candidates are partitioned uniformly into k blocks
    (:func:`_new_block_probabilities`); the blocks are put in a uniformly
    random order. Voters with the same k are drawn together.

    Returns
    -------
    classes : (n, m) int array
        ``classes[i, c]`` is the indifference class of candidate c for voter
        i, 0 being the top class and k_i - 1 the bottom one.
    n_classes : (n,) int array
        The number of classes k_i of each voter.
    """
    n_classes = rng.choice(m, size=n, p=_class_count_probabilities(m)) + 1
    classes = np.empty((n, m), dtype=np.int64)
    for k in np.unique(n_classes):
        idx = np.flatnonzero(n_classes == k)
        size = len(idx)
        p_new = _new_block_probabilities(m, int(k))
        labels = np.zeros((size, m), dtype=np.int64)
        n_open = np.ones(size, dtype=np.int64)
        for i in range(1, m):
            new = rng.random(size) < p_new[i, n_open]
            joined = np.minimum((rng.random(size) * n_open).astype(np.int64), n_open - 1)
            labels[:, i] = np.where(new, n_open, joined)
            n_open += new
        # order[v, block] = position of the block in voter v's weak order
        order = rng.permuted(np.tile(np.arange(k), (size, 1)), axis=1)
        classes[idx] = np.take_along_axis(order, labels, axis=1)
    return classes, n_classes


def _decreasing_levels(n_classes: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """(n, m) array whose row i starts with k_i = ``n_classes[i]`` i.i.d.
    U(0,1) draws sorted strictly decreasing (the remaining entries are -1).

    Rows with a tie among their k_i draws (probability ~2^-53 per pair in
    floating point) are redrawn.
    """
    n = len(n_classes)
    used = np.arange(m)[None, :] < n_classes[:, None]

    def draw(rows: np.ndarray) -> np.ndarray:
        values = np.where(used[rows], rng.random((len(rows), m)), -1.0)
        return -np.sort(-values, axis=1)

    levels = draw(np.arange(n))
    if m > 1:
        tied = np.any((np.diff(levels, axis=1) == 0) & used[:, 1:], axis=1)
        while tied.any():
            rows = np.flatnonzero(tied)
            levels[rows] = draw(rows)
            tied = np.any((np.diff(levels, axis=1) == 0) & used[:, 1:], axis=1)
    return levels


# ---------------------------------------------------------------------------
# Profile generation
# ---------------------------------------------------------------------------


def generate_impartial_weak_order_utilities(
    n_voters: int,
    n_candidates: int,
    *,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw the utilities of an Impartial Weak Order profile (steps 1-2 of
    the module docstring), without approval thresholds.

    Parameters
    ----------
    n_voters : int
        Number of voters (N).
    n_candidates : int
        Number of candidates (M).
    rng : numpy.random.Generator, optional
        Random number generator. If None, a new default Generator is created.

    Returns
    -------
    utilities : ndarray of shape (N, M)
        Utility matrix. utilities[i, j] is voter i's utility for candidate j.
        Values are in [0, 1). Candidates in the same indifference class have
        identical utility; higher-ranked classes have strictly greater utility.
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. Weak orders, uniform over the F_m weak orders.
    classes, n_classes = _sample_weak_orders(n_voters, n_candidates, rng)
    # 2. k_i utility levels per voter (k_i i.i.d. U(0,1), sorted strictly
    #    decreasing); class j (0 = top) gets level j.
    levels = _decreasing_levels(n_classes, n_candidates, rng)
    return np.take_along_axis(levels, classes, axis=1)


def generate_impartial_weak_order_profile(
    n_voters: int,
    n_candidates: int,
    *,
    tau: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a voter utility profile under the Impartial Weak Order Approval Culture.

    Parameters
    ----------
    n_voters : int
        Number of voters (N).
    n_candidates : int
        Number of candidates (M).
    tau : float
        Approval parameter, >= 0. Each voter's threshold is
        t = tau * (sum of the voter's utilities), so the voter approves
        {c : u(c) / sum_c' u(c') >= tau}. tau = 1/m approves the candidates
        at or above the voter's average utility.
    rng : numpy.random.Generator, optional
        Random number generator. If None, a new default Generator is created.

    Returns
    -------
    utilities : ndarray of shape (N, M)
        See :func:`generate_impartial_weak_order_utilities`.
    thresholds : ndarray of shape (N,)
        Per-voter approval thresholds. Voter i approves candidate j iff
        utilities[i, j] >= thresholds[i].
    """
    if not tau >= 0:
        raise ValueError(f"tau must be >= 0, got {tau}")
    utilities = generate_impartial_weak_order_utilities(n_voters, n_candidates, rng=rng)
    # Voter-specific approval thresholds: tau x utility sum
    thresholds = tau * utilities.sum(axis=1)
    return utilities, thresholds


def generate_mixture_weak_order_profile(
    n_voters: int,
    n_candidates: int,
    n_archetypes: int,
    *,
    alpha: float = 1.0,
    tau: float,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a voter profile as a mixture of K archetype blocs.

    Each archetype is a single weak-order preference profile (one row of
    utilities + one threshold) drawn from the Impartial Weak Order model.
    All voters within a bloc share their archetype's utilities and threshold.

    Bloc sizes are determined by drawing weights from a Dirichlet(alpha, ..., alpha)
    distribution and rounding to integer counts that sum to n_voters.

    Parameters
    ----------
    n_voters : int
        Total number of voters (N).
    n_candidates : int
        Number of candidates (M).
    n_archetypes : int
        Number of voter archetypes / blocs (K).
    alpha : float, default 1.0
        Dirichlet concentration parameter.
        Small alpha (< 1): a few dominant blocs (spiky distribution).
        alpha = 1: uniform over the simplex.
        Large alpha (> 1): more balanced bloc sizes.
    tau : float
        Approval parameter, >= 0: each archetype's threshold is
        tau * (sum of the archetype's utilities). See
        :func:`generate_impartial_weak_order_profile`.
    rng : numpy.random.Generator, optional
        Random number generator. If None, a new default Generator is created.

    Returns
    -------
    utilities : ndarray of shape (N, M)
        Utility matrix. Voters within the same bloc have identical rows.
    thresholds : ndarray of shape (N,)
        Per-voter approval thresholds. Voters within the same bloc share
        their archetype's threshold.
    """
    if rng is None:
        rng = np.random.default_rng()
    utilities, thresholds, *_ = generate_mixture_profile_with_blocs(
        n_voters, n_candidates, n_archetypes, alpha=alpha, tau=tau, rng=rng,
    )
    return utilities, thresholds


def generate_mixture_profile_with_blocs(
    n_voters: int,
    n_candidates: int,
    n_archetypes: int,
    *,
    alpha: float,
    tau: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Same as :func:`generate_mixture_weak_order_profile`, but also returns
    the archetype rows, bloc sizes, and per-voter bloc id.

    ``tau`` (required, >= 0) sets the archetype thresholds to
    tau * archetype utility sum; every voter of a bloc shares its
    archetype's threshold.

    Special case: when n_voters == n_archetypes, each voter gets exactly one
    archetype (pure impartial culture — no Dirichlet weights needed).

    Returns
    -------
    utilities : (N, M)
    thresholds : (N,)
    archetype_utilities : (K, M)
    archetype_thresholds : (K,)
    bloc_sizes : (K,) int
    bloc_assignment : (N,) int  (archetype id per voter)
    """
    return mixture_profile_with_blocs(
        lambda k, r: generate_impartial_weak_order_profile(k, n_candidates, tau=tau, rng=r),
        n_voters, n_archetypes, alpha=alpha, rng=rng,
    )
