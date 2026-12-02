"""Simulate rank-monotonicity bounds, winner-set agreement, and acyclic defeat.

One run draws profiles from one culture and records, for every profile, what
the summaries need (``summarize_experiments.py``):

* the majority relations ≻_M (AV–MR) and ≻_R (AV–MR_R): arcs, exact ties,
  cycles, Smith set, strong connectivity, approval-independent graph condition,
  defeated and acyclically defeated candidates;
* at every approval parameter τ: the approved share, the winner set of each
  of the 14 rules (as a bitmask), and the approval-dependent filter of both
  relations.

Cultures (``--culture``), each with m candidates and n voters:

* ``ic``: impartial culture, one uniform random strict ranking per voter,
  i.i.d. U(0,1) utilities (``src.strict_order``);
* ``strict_blocs``: K strict archetypes in Dirichlet(α)-sized blocs;
* ``iwo``: impartial weak orders, one uniform weak order per voter, U(0,1)
  levels per class (``src.impartial_weak_order``);
* ``iwo_blocs``: K weak-order archetypes in Dirichlet(α)-sized blocs.

Approval: a voter approves c iff u(c) >= τ · Σ u (Ebadian et al.).
Fully indifferent ballots are abstentions and are excluded from every rule,
including the approval scores and finalist quotas.

Sweeps (``--sweep``):

* ``tau``: α fixed (default 1); each profile is evaluated at the 20 τ of the
  calibrated grid (expected approval share equally spaced from 1 − 1/(2m) to
  1/(2m), ``src.tau_calibration.tau_grid``) and at τ = 1/m (last
  index). The grid is calibrated once per culture with n = 1000 voters, so
  the τ values are identical for every n.
* ``alpha``: bloc cultures only; τ = 1/m and one point per α of ``--alphas``.

Every profile is drawn once and evaluated at every τ of its point (common
random numbers). Its RNG is seeded with (seed, culture, n, point, profile), so
results do not depend on the number of workers or the chunk size.

The rules are evaluated through fast paths sharing the pairwise counts, the
relations and the joint approval counts. The first profile of every chunk is
cross-checked against the library functions (``src.voting_rules_v2``) at the
first and last τ. Every profile is checked for these invariants:
filter ⇒ graph condition ⇒ (cycle
and Smith set not strongly connected); strongly connected Smith set ⇒ AV–MR =
majority-approval_M (and AV–MR_R = majority-approval_R); no AV–MR winner is
acyclically defeated; with strict rankings ≻_M = ≻_R, and with n odd the
relation is complete and no profile passes the filter.

Usage:
    .venv/bin/python run_experiments.py --culture ic --n-voters 1000
    .venv/bin/python run_experiments.py --culture iwo_blocs --sweep alpha
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from src.impartial_weak_order import generate_mixture_profile_with_blocs as iwo_profile
from src.rank_monotonicity import vulnerability_filter, graph_diagnostics
from src.strict_order import generate_strict_mixture_profile_with_blocs as strict_profile
from src.tau_calibration import calibrate, tau_grid
from src.voting_rules_v2 import (
    _build_approval_pair_count,
    _build_pairwise_matrix,
    _find_max_tied,
    _majority_relation,
    _multiple_runoffs_core,
    _non_abstaining_mask,
    _top2_runoff_all_outcomes_pw,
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

RULES = ("AV", "AVMR-abs", "AVMR-rel", "Smith-AV", "Maj-AV", "MAVR", "PAVR", "CCAVR",
         "S-PAVR", "S-CCAVR", "S-PhrR", "SAVR", "EnePhrR-Droop", "EnePhrR-Hare")
PAIR_COUNT_RULES = {"PAVR": pavr_v2, "CCAVR": ccavr_v2, "S-PAVR": s_pavr_v2,
                    "S-CCAVR": s_ccavr_v2, "S-PhrR": s_phragmen_runoff_v2,
                    "EnePhrR-Droop": enephr_droop_runoff_v2, "EnePhrR-Hare": enephr_hare_runoff_v2}
KINDS = ("absolute", "relative")


@dataclass(frozen=True)
class Culture:
    key: str
    code: int  # RNG stream
    strict: bool
    impartial: bool  # one archetype per voter

    def generator(self):
        return strict_profile if self.strict else iwo_profile

    def n_blocs(self, n_voters: int, n_blocs: int) -> int:
        return n_voters if self.impartial else n_blocs


CULTURES = {c.key: c for c in (
    Culture("ic", 1, True, True),
    Culture("strict_blocs", 2, True, False),
    Culture("iwo", 3, False, True),
    Culture("iwo_blocs", 4, False, False),
)}


@dataclass(frozen=True)
class Task:
    culture: str
    n_candidates: int
    n_voters: int
    n_blocs: int
    seed: int
    point: int
    alpha: float
    taus: tuple[float, ...]
    start: int
    stop: int


# ---------------------------------------------------------------------------
# One profile
# ---------------------------------------------------------------------------


def bitmask(winners) -> int:
    return int(sum(1 << int(w) for w in winners))


def best_of(members, scores) -> list[int]:
    members = list(members)
    return [members[i] for i in _find_max_tied(scores[members])]


def winners_at_tau(u, appr, pw, beats, smith) -> dict[str, list[int]]:
    """Winner sets of the 14 rules, from shared precomputations."""
    scores = appr.sum(axis=0).astype(float)
    pc = _build_approval_pair_count(appr)
    out = {
        "AV": _find_max_tied(scores),
        "AVMR-abs": _multiple_runoffs_core(beats["absolute"], scores),
        "AVMR-rel": _multiple_runoffs_core(beats["relative"], scores),
        "Smith-AV": best_of(smith["absolute"], scores),
        "Maj-AV": best_of(smith["relative"], scores),
        "MAVR": _top2_runoff_all_outcomes_pw(pw[0], scores),
        "SAVR": sav_runoff_v2(u, appr, pw),
    }
    for name, rule in PAIR_COUNT_RULES.items():
        out[name] = rule(u, appr, pw, _pc=pc)
    return out


def cross_check(u, appr, pw, winners) -> None:
    """Check exact equality with the possible-winner sets from the library rules."""
    library = {
        "AV": approval_v2(appr),
        "AVMR-abs": approval_multiple_runoffs_v2(u, appr, pw, majority="absolute"),
        "AVMR-rel": approval_multiple_runoffs_v2(u, appr, pw, majority="relative"),
        "Smith-AV": majority_approval_m_v2(u, appr, pw),
        "Maj-AV": majority_approval_r_v2(u, appr, pw),
        "MAVR": approval_top2_runoff_v2(u, appr, pw),
        "SAVR": sav_runoff_v2(u, appr, pw),
    }
    library.update({name: rule(u, appr, pw) for name, rule in PAIR_COUNT_RULES.items()})
    for name in RULES:
        assert sorted(winners[name]) == sorted(library[name]), name


def evaluate(u: np.ndarray, taus: np.ndarray, culture: Culture, check: bool) -> dict:
    """Evaluate one generated profile at each threshold, excluding abstainers."""
    active = _non_abstaining_mask(u)
    if not active.all():
        u = u[active]
    n, m = u.shape
    pw = _build_pairwise_matrix(u)
    beats = {k: _majority_relation(*pw, k) for k in KINDS}
    diag = {k: graph_diagnostics(beats[k]) for k in KINDS}
    smith = {k: diag[k].smith for k in KINDS}
    upper = np.triu(np.ones((m, m), dtype=bool), 1)
    rec = {
        "n_active": pw[1],
        "exact_ties": int((upper & (pw[0] == pw[0].T)).sum()),
        "missing": np.array([int((upper & ~beats[k] & ~beats[k].T).sum()) for k in KINDS]),
        "cyclic": np.array([diag[k].cyclic for k in KINDS]),
        "smith_sc": np.array([diag[k].smith_strongly_connected for k in KINDS]),
        "graph_bound": np.array([diag[k].graph_bound for k in KINDS]),
        "smith_mask": np.array([bitmask(diag[k].smith) for k in KINDS]),
        "defeated_mask": np.array([bitmask(np.flatnonzero(diag[k].defeated)) for k in KINDS]),
        "acyclic_defeated_mask": np.array(
            [bitmask(np.flatnonzero(diag[k].defeated & ~diag[k].on_cycle)) for k in KINDS]),
        "winners": np.zeros((len(taus), len(RULES)), dtype=np.uint16),
        "filter": np.zeros((len(taus), len(KINDS)), dtype=bool),
        "approved_share": np.zeros(len(taus)),
    }
    for k, kind in enumerate(KINDS):
        d = diag[kind]
        assert not d.graph_bound or (d.cyclic and not d.smith_strongly_connected)
    if culture.strict:
        assert np.array_equal(beats["absolute"], beats["relative"])
        if n % 2:
            assert rec["missing"].sum() == 0
    row_sums = u.sum(axis=1)
    for i, tau in enumerate(taus):
        t = tau * row_sums
        appr = u >= t[:, None]
        w = winners_at_tau(u, appr, pw, beats, smith)
        scores = appr.sum(axis=0).astype(float)
        rec["winners"][i] = [bitmask(w[name]) for name in RULES]
        rec["approved_share"][i] = appr.mean() if n else 0.0
        for k, kind in enumerate(KINDS):
            flt = vulnerability_filter(beats[kind], scores)
            rec["filter"][i, k] = flt.possibly_vulnerable
            assert list(flt.winners) == w["AVMR-abs" if k == 0 else "AVMR-rel"]
            assert diag[kind].graph_bound or not flt.possibly_vulnerable
        for kind, avmr, smith_rule in (("absolute", "AVMR-abs", "Smith-AV"),
                                       ("relative", "AVMR-rel", "Maj-AV")):
            if diag[kind].smith_strongly_connected:
                assert w[avmr] == w[smith_rule]
            acyclic = diag[kind].defeated & ~diag[kind].on_cycle
            assert not acyclic[w[avmr]].any()
        if culture.strict:
            assert w["AVMR-abs"] == w["AVMR-rel"] and w["Smith-AV"] == w["Maj-AV"]
            if n % 2:
                assert not rec["filter"][i].any() and w["AVMR-abs"] == w["Smith-AV"]
        if check and i in (0, len(taus) - 1):
            cross_check(u, appr, pw, w)
    return rec


def run_chunk(task: Task) -> tuple[Task, list[dict]]:
    culture = CULTURES[task.culture]
    k = culture.n_blocs(task.n_voters, task.n_blocs)
    taus = np.array(task.taus)
    out = []
    for e in range(task.start, task.stop):
        rng = np.random.default_rng([task.seed, culture.code, task.n_voters, task.point, e])
        u, _, _, _, sizes, _ = culture.generator()(
            task.n_voters, task.n_candidates, k, alpha=task.alpha, tau=0.0, rng=rng,
        )
        rec = evaluate(u, taus, culture, check=e == task.start)
        rec["largest_bloc"] = int(sizes.max())
        out.append(rec)
    return task, out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def tau_values(culture: Culture, m: int, n_blocs: int, alpha: float, seed: int,
               n_tau: int, n_calibration: int) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated grid (20 τ, increasing) + τ = 1/m, and the target shares
    (NaN for 1/m). Calibration always uses 1000 voters."""
    n_cal = 1000
    cal = calibrate(culture.generator(), m, n_cal, culture.n_blocs(n_cal, n_blocs), alpha,
                    seed, n_calibration)
    taus, targets = tau_grid(cal, m, n_tau)
    return np.append(taus, 1.0 / m), np.append(targets, np.nan)


def collect(results: list[dict], n_points: int, n_profiles: int, n_taus: int,
            place: list[tuple[int, int]]) -> dict[str, np.ndarray]:
    shape = (n_points, n_profiles)
    arrays = {
        "n_active": np.zeros(shape, dtype=np.int64),
        "largest_bloc": np.zeros(shape, dtype=np.int64),
        "exact_ties": np.zeros(shape, dtype=np.int16),
        "missing": np.zeros(shape + (2,), dtype=np.int16),
        "cyclic": np.zeros(shape + (2,), dtype=bool),
        "smith_sc": np.zeros(shape + (2,), dtype=bool),
        "graph_bound": np.zeros(shape + (2,), dtype=bool),
        "smith_mask": np.zeros(shape + (2,), dtype=np.uint16),
        "defeated_mask": np.zeros(shape + (2,), dtype=np.uint16),
        "acyclic_defeated_mask": np.zeros(shape + (2,), dtype=np.uint16),
        "winners": np.zeros(shape + (n_taus, len(RULES)), dtype=np.uint16),
        "filter": np.zeros(shape + (n_taus, 2), dtype=bool),
        "approved_share": np.zeros(shape + (n_taus,), dtype=np.float32),
    }
    for (p, e), rec in zip(place, results):
        for key, arr in arrays.items():
            arr[p, e] = rec[key]
    return arrays


def fmt_duration(seconds: float) -> str:
    """Format a duration as HhMmSs, MmSs or Ss."""
    h, rem = divmod(max(0, round(seconds)), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--culture", required=True, choices=sorted(CULTURES))
    p.add_argument("--sweep", default="tau", choices=("tau", "alpha"))
    p.add_argument("--n-candidates", type=int, default=12)
    p.add_argument("--n-voters", type=int, default=1000)
    p.add_argument("--n-blocs", type=int, default=20)
    p.add_argument("--alpha", type=float, default=1.0, help="Dirichlet α (tau sweep)")
    p.add_argument("--alphas", default="0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10,20,50,100",
                   help="comma-separated α grid (alpha sweep)")
    p.add_argument("--n-profiles", type=int, default=10000, help="profiles per point")
    p.add_argument("--n-tau", type=int, default=20)
    p.add_argument("--n-calibration", type=int, default=1000,
                   help="calibration profiles (tau sweep only)")
    p.add_argument("--chunk", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("-o", "--output", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    culture = CULTURES[args.culture]
    m = args.n_candidates
    if not 2 <= m <= 16:
        sys.exit("Error: at least two candidates are needed, and uint16 masks allow at most 16.")
    if args.sweep == "alpha" and culture.impartial:
        sys.exit("Error: the alpha sweep needs a bloc culture.")
    n_profiles = args.n_profiles
    n_calibration = args.n_calibration if args.sweep == "tau" else 0

    start = time.monotonic()
    if args.sweep == "tau":
        alphas = np.array([args.alpha])
        taus, targets = tau_values(culture, m, args.n_blocs, args.alpha, args.seed,
                                   args.n_tau, n_calibration)
        print(f"Calibrated τ grid ({fmt_duration(time.monotonic() - start)}): "
              + ", ".join(f"{t:.4f}" for t in taus), flush=True)
    else:
        alphas = np.array([float(a) for a in args.alphas.split(",")])
        taus, targets = np.array([1.0 / m]), np.array([np.nan])

    k = culture.n_blocs(args.n_voters, args.n_blocs)
    tasks = [Task(culture.key, m, args.n_voters, k, args.seed, p, float(a), tuple(taus),
                  s, min(s + args.chunk, n_profiles))
             for p, a in enumerate(alphas) for s in range(0, n_profiles, args.chunk)]
    print(f"{culture.key}, sweep={args.sweep}, m={m}, n={args.n_voters}, K={k}, "
          f"α={','.join(f'{a:g}' for a in alphas)}, {n_profiles} profiles per point, "
          f"{len(taus)} τ, {len(tasks)} chunks, {args.workers} workers", flush=True)

    results, place = [], []
    done = 0
    step = max(1, len(tasks) // 20)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for task, recs in pool.map(run_chunk, tasks):
            results += recs
            place += [(task.point, e) for e in range(task.start, task.stop)]
            done += 1
            if done % step == 0 or done == len(tasks):
                elapsed = time.monotonic() - start
                print(f"  {done}/{len(tasks)} chunks, {fmt_duration(elapsed)}", flush=True)

    arrays = collect(results, len(alphas), n_profiles, len(taus), place)
    output = args.output or (f"output/synthetic/experiments_{culture.key}_n{args.n_voters}"
                             f"_{args.sweep}.npz")
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    np.savez_compressed(
        output, **arrays, taus=taus, target_share=targets, alphas=alphas,
        rules=np.array(RULES), kinds=np.array(KINDS),
        culture=culture.key, strict=culture.strict, impartial=culture.impartial,
        sweep=args.sweep, n_candidates=m, n_voters=args.n_voters, n_blocs=k,
        seed=args.seed, n_calibration=n_calibration,
    )
    print(f"Written {output} ({fmt_duration(time.monotonic() - start)})")


if __name__ == "__main__":
    main()
