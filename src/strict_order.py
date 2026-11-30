"""Impartial strict-order culture with U(0,1) utilities.

Each voter (or archetype):

1. ranks the m candidates by a uniformly random permutation;
2. draws m independent U(0,1) utility levels, sorted strictly decreasing and
   assigned along the ranking (so the utilities are i.i.d. U(0,1) and the
   preference is strict, no indifference);
3. gets an approval threshold t: an independent t ~ U(0,1) by default, or,
   with ``tau`` (Ebadian et al. style), t = tau * sum_c u(c), i.e. the voter
    approves candidates whose utility is at least tau times her total utility
   (tau = 1/m: the candidates at or above the voter's average utility).

The approval set is {c : u(c) >= t}. The mixture version expands K such
archetypes into Dirichlet-sized blocs with
:func:`src.weak_order_common.mixture_profile_with_blocs`, exactly as the
mixture of Impartial Weak Orders of :mod:`src.impartial_weak_order`.
"""

from __future__ import annotations

import numpy as np

from src.weak_order_common import mixture_profile_with_blocs


def _strictly_decreasing_rows(n: int, m: int, rng: np.random.Generator) -> np.ndarray:
    """(n, m) array of U(0,1) draws, each row sorted strictly decreasing.

    Rows with a tie (probability ~2^-53 per pair in floating point) are
    redrawn.
    """
    levels = -np.sort(-rng.random((n, m)), axis=1)
    if m > 1:
        tied = np.any(np.diff(levels, axis=1) == 0, axis=1)
        while tied.any():
            levels[tied] = -np.sort(-rng.random((int(tied.sum()), m)), axis=1)
            tied = np.any(np.diff(levels, axis=1) == 0, axis=1)
    return levels


def generate_strict_profile(
    n_voters: int,
    n_candidates: int,
    *,
    tau: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a strict utility profile (random ranking, U(0,1) utilities).

    Parameters
    ----------
    n_voters : int
        Number of voters (N).
    n_candidates : int
        Number of candidates (M).
    tau : float, optional
        If None (default), each voter draws an independent threshold
        t ~ U(0,1). Otherwise t = tau * (sum of the voter's utilities), so
        the voter approves {c : u(c) / sum_c' u(c') >= tau}. Must be >= 0.
    rng : numpy.random.Generator, optional
        Random number generator. If None, a new default Generator is created.

    Returns
    -------
    utilities : ndarray of shape (N, M)
        utilities[i, j] is voter i's utility for candidate j; the values of a
        row are pairwise distinct and in [0, 1).
    thresholds : ndarray of shape (N,)
        Voter i approves candidate j iff utilities[i, j] >= thresholds[i].
    """
    if tau is not None and not tau >= 0:
        raise ValueError(f"tau must be >= 0, got {tau}")
    if rng is None:
        rng = np.random.default_rng()

    n, m = n_voters, n_candidates
    ranking = rng.permuted(np.tile(np.arange(m), (n, 1)), axis=1)  # ranking[i, r] = rank-r candidate
    levels = _strictly_decreasing_rows(n, m, rng)
    utilities = np.empty((n, m), dtype=np.float64)
    np.put_along_axis(utilities, ranking, levels, axis=1)

    if tau is None:
        thresholds = rng.random(n)
    else:
        thresholds = tau * utilities.sum(axis=1)
    return utilities, thresholds


def generate_strict_mixture_profile_with_blocs(
    n_voters: int,
    n_candidates: int,
    n_archetypes: int,
    *,
    alpha: float,
    tau: float | None = None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mixture of K strict archetypes (:func:`generate_strict_profile`) in
    Dirichlet(alpha)-sized blocs; every voter of a bloc shares its
    archetype's utilities and threshold.

    Same signature and returns as
    :func:`src.impartial_weak_order.generate_mixture_profile_with_blocs`:
    (utilities (N, M), thresholds (N,), archetype utilities (K, M),
    archetype thresholds (K,), bloc sizes (K,), bloc assignment (N,)).
    """
    return mixture_profile_with_blocs(
        lambda k, r: generate_strict_profile(k, n_candidates, tau=tau, rng=r),
        n_voters, n_archetypes, alpha=alpha, rng=rng,
    )
