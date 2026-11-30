"""Archetype blocs shared by the utility profile generators.

Used by :mod:`src.impartial_weak_order` (uniform weak orders) and
:mod:`src.strict_order` (strict rankings): Dirichlet-weighted archetype blocs
expanded to a voter population.
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def _round_to_integers(weights: np.ndarray, total: int) -> np.ndarray:
    """Round fractional weights to integers summing exactly to total.

    Uses largest-remainder method: floor each weight*total, then distribute
    the remaining units to the entries with the largest fractional parts.
    Guarantees every entry is >= 1 when total >= len(weights) (which is
    always the case for N >= K voters).

    Parameters
    ----------
    weights : ndarray of shape (K,)
        Non-negative weights summing to ~1.
    total : int
        Desired integer sum (N).

    Returns
    -------
    sizes : ndarray of shape (K,), dtype int
        Integer counts summing to total, each >= 1.
    """
    K = len(weights)
    assert total >= K, "Need at least as many voters as archetypes"

    # Reserve 1 per bloc, distribute remaining N-K proportionally
    remaining = total - K
    raw = weights * remaining
    floors = np.floor(raw).astype(int)
    remainders = raw - floors

    deficit = remaining - floors.sum()
    # Give the extra units to the K entries with largest remainders
    if deficit > 0:
        top_indices = np.argsort(-remainders)[:deficit]
        floors[top_indices] += 1

    # Add back the 1-per-bloc guarantee
    sizes = floors + 1
    assert sizes.sum() == total
    return sizes


ArchetypeDraw = Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]


def mixture_profile_with_blocs(
    draw_archetypes: ArchetypeDraw,
    n_voters: int,
    n_archetypes: int,
    *,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand K archetype ballots into an N-voter profile of Dirichlet-sized blocs.

    ``draw_archetypes(K, rng)`` returns the archetype utilities (K, M) and
    thresholds (K,). All voters of a bloc share their archetype's row and
    threshold. Bloc weights are drawn from Dirichlet(alpha, ..., alpha) and
    rounded to integer sizes >= 1 summing to N.

    Special case: when n_voters == n_archetypes, each voter gets exactly one
    archetype (no Dirichlet draw).

    Returns
    -------
    utilities : (N, M)
    thresholds : (N,)
    archetype_utilities : (K, M)
    archetype_thresholds : (K,)
    bloc_sizes : (K,) int
    bloc_assignment : (N,) int  (archetype id per voter, contiguous blocs)
    """
    if n_archetypes > n_voters:
        raise ValueError(
            f"n_archetypes ({n_archetypes}) must be <= n_voters ({n_voters})"
        )

    arch_u, arch_t = draw_archetypes(n_archetypes, rng)

    if n_voters == n_archetypes:
        bloc_sizes = np.ones(n_archetypes, dtype=np.intp)
    else:
        weights = rng.dirichlet(np.full(n_archetypes, alpha))
        bloc_sizes = _round_to_integers(weights, n_voters)

    bloc_assignment = np.repeat(np.arange(n_archetypes, dtype=np.int64), bloc_sizes)
    utilities = arch_u[bloc_assignment]
    thresholds = arch_t[bloc_assignment]
    return utilities, thresholds, arch_u, arch_t, bloc_sizes, bloc_assignment
