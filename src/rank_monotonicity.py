"""Necessary conditions for rank-monotonicity violations of AV-MR.

The approval-dependent filter requires a winner x reachable from a strictly more-approved,
unshielded candidate z in the original majority graph. A witness (x, z, y)
records a defeater y of z that z cannot reach. The filter neither searches
for raises nor checks which arcs a raise could create. A negative flag rules out a
violation, but a positive flag does not establish one.

The approval-independent graph condition only asks whether some
unshielded candidate can reach a shielded candidate.

The same statement holds for AV-MR_R with the relative majority relation,
its beatpaths and its Smith set: pass the relative relation
(``_majority_relation(pw, n, "relative")``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.voting_rules_v2 import (
    _approval_scores,
    _build_pairwise_matrix,
    _majority_relation,
    _multiple_runoffs_core,
    _tolerance,
    _top_cycle,
    _transitive_closure,
)


@dataclass(frozen=True)
class VulnerabilityFilter:
    """Result of the approval-dependent filter on one majority relation.

    Attributes:
        winners: AV-MR winners (for the chosen relation).
        smith: Smith set S of the relation.
        smith_strongly_connected: every member of S has a beatpath to every
            other member (then no raise can make a winner lose).
        winner_defeated: some winner is beaten by some candidate.
        witnesses: every (x, z, y) with x a winner, z strictly more approved
            than x and reaching x, and y a defeater of z that z cannot reach.
    """

    winners: tuple[int, ...]
    smith: tuple[int, ...]
    smith_strongly_connected: bool
    winner_defeated: bool
    witnesses: tuple[tuple[int, int, int], ...]

    @property
    def possibly_vulnerable(self) -> bool:
        """Whether the necessary condition holds; not evidence of a violation."""
        return bool(self.witnesses)


def _unshielded_by(beats: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Entry [z, y] holds if y beats z and z has no beatpath back to y."""
    return beats.T & ~reach


def vulnerability_filter(beats: np.ndarray, scores: np.ndarray) -> VulnerabilityFilter:
    """Apply the pre-raise test to a majority relation and approval scores.

    Args:
        beats: (M, M) boolean asymmetric relation, ``beats[a, b]`` = a beats b
            (absolute or relative majority, see ``_majority_relation``).
        scores: (M,) approval scores.
    """
    beats = np.asarray(beats, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    reach = _transitive_closure(beats)  # reach[a, b]: beatpath of positive length a -> b
    winners = tuple(_multiple_runoffs_core(beats, scores))
    smith = tuple(_top_cycle(beats))

    off_diag = ~np.eye(len(smith), dtype=bool)
    strongly_connected = bool(reach[np.ix_(smith, smith)][off_diag].all())
    winner_defeated = any(beats[:, x].any() for x in winners)

    bad_y = _unshielded_by(beats, reach)
    unshielded = bad_y.any(axis=1)
    tol = _tolerance(scores.max(initial=0.0))
    witnesses: list[tuple[int, int, int]] = []
    for x in winners:
        zs = np.flatnonzero(unshielded & (scores > scores[x] + tol) & reach[:, x])
        for z in zs:
            for y in np.flatnonzero(bad_y[z]):
                witnesses.append((int(x), int(z), int(y)))

    return VulnerabilityFilter(winners, smith, strongly_connected, winner_defeated,
                               tuple(witnesses))


def _graph_bound(beats: np.ndarray, reach: np.ndarray) -> bool:
    unshielded = _unshielded_by(beats, reach).any(axis=1)
    return bool(reach[np.ix_(unshielded, ~unshielded)].any())


def graph_condition(beats: np.ndarray) -> bool:
    """Whether an unshielded candidate can reach a shielded one."""
    beats = np.asarray(beats, dtype=bool)
    return _graph_bound(beats, _transitive_closure(beats))


@dataclass(frozen=True)
class GraphDiagnostics:
    """Approval-free description of one majority relation.

    Attributes:
        n_arcs: number of arcs.
        cyclic: the relation has a cycle.
        smith: Smith set S of the relation.
        smith_strongly_connected: every member of S has a beatpath to every
            other member (this rules out rank-monotonicity violations).
        graph_bound: the graph condition holds (necessary for
            a violation, whatever the approvals).
        defeated: (M,) some candidate beats c.
        on_cycle: (M,) c has a beatpath to itself. A defeated candidate that
            is not on a cycle is acyclically defeated.
    """

    n_arcs: int
    cyclic: bool
    smith: tuple[int, ...]
    smith_strongly_connected: bool
    graph_bound: bool
    defeated: np.ndarray
    on_cycle: np.ndarray


def graph_diagnostics(beats: np.ndarray) -> GraphDiagnostics:
    """:class:`GraphDiagnostics` of the asymmetric relation ``beats``."""
    beats = np.asarray(beats, dtype=bool)
    reach = _transitive_closure(beats)
    smith = tuple(_top_cycle(beats))
    s = np.array(smith)
    strongly_connected = bool(reach[np.ix_(s, s)][~np.eye(len(s), dtype=bool)].all())
    on_cycle = np.diag(reach).copy()
    return GraphDiagnostics(
        n_arcs=int(beats.sum()),
        cyclic=bool(on_cycle.any()),
        smith=smith,
        smith_strongly_connected=strongly_connected,
        graph_bound=_graph_bound(beats, reach),
        defeated=beats.any(axis=0),
        on_cycle=on_cycle,
    )
