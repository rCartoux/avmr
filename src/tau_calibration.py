"""Calibration of the approval parameter τ against the approved share.

A voter with utilities u approves c iff u(c) >= τ · Σ u, i.e. iff
u(c) / Σ u >= τ (Ebadian et al.). The average share of approved candidates
is a decreasing function s(τ), from 100% at τ = 0 to 0% once τ exceeds every
ratio u(c) / Σ u. It depends on the culture, so it is estimated from sample
profiles of the culture: the utilities do not depend on τ, so one set of
profiles gives s(τ) exactly for every τ (voters weighted by bloc size, as in
an election).

The τ grid has the τ values whose expected approval is equally spaced from

    s(τ_1) = 1 − 1/(2m)   down to   s(τ_n) = 1/(2m)

(on average half a candidate disapproved, resp. approved, per voter). The τ
values are not equally spaced: their density is proportional to |ds/dτ|.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.voting_rules_v2 import _non_abstaining_mask

_CALIBRATION_STREAM = 0xCA1B  # RNG of the calibration profiles: [seed, this]


@dataclass(frozen=True)
class Calibration:
    """Empirical approval curve s(τ) of the sample profiles.

    ``ratios`` are the sorted values u(c) / Σ u over every (archetype,
    candidate) pair of the sample, and ``survival[j]`` is the voter-weighted
    share of pairs with ratio >= ratios[j], i.e. s(ratios[j]).
    """
    ratios: np.ndarray
    survival: np.ndarray
    n_profiles: int

    @property
    def tau_min(self) -> float:
        """For τ <= tau_min every candidate is approved (s = 100%)."""
        return float(self.ratios[0])

    @property
    def tau_max(self) -> float:
        """For τ > tau_max no candidate is approved (s = 0%)."""
        return float(self.ratios[-1])

    def share(self, tau: np.ndarray | float) -> np.ndarray:
        """Average share of approved candidates at ``tau`` (approve iff ratio >= τ)."""
        idx = np.searchsorted(self.ratios, tau, side="left")
        return np.append(self.survival, 0.0)[idx]

    def tau_for_share(self, share: np.ndarray | float) -> np.ndarray:
        """Inverse of :meth:`share` (linear interpolation between sample ratios)."""
        return np.interp(share, self.survival[::-1], self.ratios[::-1])


def calibrate(generator: Callable, n_candidates: int, n_voters: int, n_blocs: int,
              alpha: float, seed: int, n_profiles: int) -> Calibration:
    """Estimate s(τ) from ``n_profiles`` profiles of ``generator``.

    ``generator`` has the signature and returns of the culture generators
    (:func:`src.impartial_weak_order.generate_mixture_profile_with_blocs`,
    :func:`src.strict_order.generate_strict_mixture_profile_with_blocs`):
    ``(n_voters, n_candidates, n_blocs, alpha=, tau=, rng=)`` returning
    ``(u, t, archetype utilities, archetype thresholds, bloc sizes, ...)``.
    Each (archetype, candidate) pair is weighted by bloc size, omitting
    fully indifferent archetypes. The profiles use the RNG ``[seed, 0xCA1B]``.
    """
    rng = np.random.default_rng([seed, _CALIBRATION_STREAM])
    ratios, weights = [], []
    for _ in range(n_profiles):
        # The thresholds are not used: any τ gives the same utilities.
        _, _, arch_u, _, sizes, _ = generator(
            n_voters, n_candidates, n_blocs, alpha=alpha, tau=0.0, rng=rng,
        )
        active = _non_abstaining_mask(arch_u)
        if not active.all():
            arch_u, sizes = arch_u[active], sizes[active]
        ratios.append(arch_u / arch_u.sum(axis=1, keepdims=True))
        weights.append(np.repeat(sizes[:, None] / n_voters, n_candidates, axis=1))
    r = np.concatenate(ratios).ravel()
    w = np.concatenate(weights).ravel()
    if not r.size:
        raise ValueError("cannot calibrate without non-abstaining voters")
    order = np.argsort(r, kind="stable")
    r, w = r[order], w[order] / w.sum()
    survival = np.cumsum(w[::-1])[::-1]
    survival[0] = 1.0  # exact (cumsum drift)
    return Calibration(ratios=r, survival=survival, n_profiles=n_profiles)


def target_shares(n_candidates: int, n_tau: int) -> np.ndarray:
    """Expected approval of the ``n_tau`` grid points, decreasing and equally
    spaced from 1 − 1/(2m) down to 1/(2m)."""
    edge = 1.0 / (2 * n_candidates)
    return np.linspace(1.0 - edge, edge, n_tau)


def tau_grid(cal: Calibration, n_candidates: int, n_tau: int) -> tuple[np.ndarray, np.ndarray]:
    """``n_tau`` increasing τ values whose expected approval is equally spaced
    from 1 − 1/(2m) (lowest τ) to 1/(2m) (highest τ).

    Returns (taus, target shares). All τ lie in [tau_min, tau_max], the range
    where the sample approval is neither 100% nor 0%.
    """
    targets = target_shares(n_candidates, n_tau)
    taus = cal.tau_for_share(targets)
    if np.any(np.diff(taus) <= 0):
        raise ValueError("calibration too coarse: tau grid not strictly increasing; "
                         "increase n_calibration or decrease n_tau")
    return taus, targets
