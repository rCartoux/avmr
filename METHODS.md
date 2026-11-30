# Methods

## Ballots and majority graphs

Rows represent voters, columns represent candidates. Larger values encode
higher ranks, equal values encode indifference, and approvals are a separate
Boolean matrix. An approval set contains whole top indifference classes.
Fully indifferent ballots are abstentions. A voter tied on just one pair
contributes to neither count on that pair but still counts as an active voter.

Let `rho(a, b)` count active voters who strictly prefer `a` to `b`. An
absolute-majority arc `a → b` requires `rho(a, b) > n_active / 2`; a
relative-majority arc requires `rho(a, b) > rho(b, a)`. They coincide on
strict rankings. A beatpath is a directed path of positive length, so a
candidate reaches itself only if it lies on a cycle.

## Winner sets

[`src/voting_rules_v2.py`](src/voting_rules_v2.py) implements all 14 rules.
NumPy builds the pairwise counts, and Warshall's algorithm computes beatpaths
from the adjacency matrix. Candidate indices in the Python APIs are zero-based.

- **AV:** return everyone with the highest approval score.
- **AV–MR and AV–MR_R:** use the absolute and relative graphs, respectively.
  A candidate is *shielded* if it can reach every candidate that beats it.
  For each tied approval leader `p`, find the shielded candidates that can
  reach `p`. If there are none, keep `p`; otherwise, take all highest-scoring
  candidates in that set. Return the union across starting leaders. A
  shielded approval leader on a cycle can qualify via its beatpath to itself.
- **Majority-approval_M and majority-approval_R:** return the most approved
  members of the appropriate Smith set, the smallest nonempty set each of
  whose members beats everyone outside it. The code finds it by reachability
  in the weak graph with a step `a → b` whenever `b` does not beat `a`.
- **Two-finalist runoffs:** explore every tied finalist pair. For each
  pair take the candidate with the greater pairwise count, or both if tied;
  then take the union. Let `A(x)` count approvals for `x` and `J(x,y)` count
  ballots approving both `x` and `y`.

| Runoff rule | How it selects finalists |
|---|---|
| MAVR | Two highest approval scores |
| PAVR / CCAVR | Pair maximizing `A(x) + A(y) − β J(x,y)`, with `β = 1/2` / `1` |
| S-PAVR / S-CCAVR | Any approval leader `x`, then maximize `A(y) − β J(x,y)` over `y ≠ x`, with `β = 1/2` / `1` |
| S-PhrR | Any approval leader `x`, then minimize `(1 + J(x,y) / A(x)) / A(y)` over `y ≠ x` |
| EnePhrR (Droop / Hare) | Any approval leader `x`, then maximize `A(y) − min(1, Q / A(x)) J(x,y)` over `y ≠ x`, with `Q = n_active/3` / `n_active/2` |
| SAVR | Two highest split-approval scores; each nonempty ballot gives `1 / |A_i|` to each approved candidate |

With no approvals all nine two-finalist rules allow every pair. EnePhrR
uses multiplier `1` when the leader has zero approvals. S-PhrR treats a
second finalist with zero approvals as having infinite load; if all second
finalists have infinite load or the leader has zero approvals, all other
candidates are eligible. An empty approval ballot contributes zero to SAVR.

## Reported metrics

[`src/rank_monotonicity.py`](src/rank_monotonicity.py) computes two pre-raise
tests independently for each majority relation:

- **Graph condition:** an unshielded candidate has a beatpath to a shielded
  candidate.
- **Approval-dependent filter:** an unshielded candidate that is strictly
  more approved than an AV–MR winner has a beatpath to that winner.

Count each profile at most once per test, relation and applicable threshold.
The filter implies the graph condition, which requires a cycle and a Smith
set that is not strongly connected. Neither test searches for a raising move.
A negative flag rules out violations; a positive flag contributes to an
upper bound, not a count of observed violations.

Two rules agree only when their sets of possible winners are exactly equal.
For acyclic defeat, flag the profile if at least one possible winner is
beaten but lies on no cycle of the relation in question. Arc density is the
share of unordered candidate pairs joined by an arc.

## Synthetic profiles and approvals

- **IC:** draw a uniform strict ranking and assign independent uniform
  utility draws in decreasing order.
- **IWO:** draw the number `k` of classes with probability proportional to
  `k! × S(m,k)`, where `S` is a Stirling number of the second kind. Draw a
  uniform partition into `k` classes and order them uniformly. Sort `k`
  independent uniform utilities and assign one per class.
- **Strict blocs and IWO blocs:** draw 20 IC or IWO archetypes. Draw symmetric
  Dirichlet weights with concentration κ (called `alpha` in the code). Give
  each bloc one voter, floor its weighted share of the remaining voters, and
  allocate the leftover voters by largest remainder (`np.argsort(-remainders)`).
  Every member of a bloc casts the same ballot.

Voters approve each candidate whose utility is at least `τ × sum(utilities)`.
At `τ = 1/m` this is the at-or-above-mean utility cutoff. For each culture,
[`src/tau_calibration.py`](src/tau_calibration.py) sorts utility shares from
1,000 calibration profiles of 1,000 voters, weighted by bloc size. It
linearly interpolates the reversed weighted tail curve to target 20 equally
spaced approval shares from `1 − 1/(2m)` down to `1/(2m)`. The same grid is
used for all electorate sizes; `1/m` is appended as its last point. A profile
is drawn once and reused for all thresholds in its run.

| Run | Cultures | Voters | Thresholds |
|---|---|---:|---|
| Main | All four | 1,000 | 20 calibrated values and `1/m` |
| Large electorate | All four | 10,000 | Same values |
| Odd electorate | IC, strict blocs | 1,001 | Same values |
| Bloc concentration | Strict blocs, IWO blocs | 1,000 | `1/m` |

All runs use 12 candidates and 10,000 profiles per point. The bloc cultures
use κ = 1 except in the concentration sweep, where κ is
`0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100`. Largest-bloc
statistics are based on the resulting integer bloc sizes, not on unrounded
weights or a separate draw.

Calibration uses NumPy's `default_rng([seed, 0xCA1B])` separately for each
culture. Each profile uses `[seed, culture_code, n, point_index, profile_index]`,
where `n` is the nominal electorate size. The base seed is `0`; culture
codes `1`–`4` denote IC, strict blocs, IWO and IWO blocs. Both indices are
zero-based. The point index is `0` for a threshold sweep and the index of κ
for a concentration sweep, giving the κ = 1 concentration point a distinct
stream from the main run. Chunking and worker count do not change the streams.

[`run_experiments.py`](run_experiments.py) writes `.npz` archives. Their axes
are parameter point, profile, and, where applicable, threshold and rule or
majority relation. Winner membership uses bit `j` for candidate index `j`.
The archive includes the rule labels and relation order (absolute, relative);
`Smith-AV` and `Maj-AV` are the absolute and relative majority-approval rules.

## PrefLib profiles

[`src/preflib_io.py`](src/preflib_io.py) keeps ranked classes in order and
ties all unranked candidates below them. Grade categories become indifference
classes, and an ungraded candidate joins the lowest grade. The numeric
ratings file uses the same convention. Each file is processed in full with
its ballot multiplicities (not survey weights). Approval-only files are
excluded. The default analysis uses only the graph condition, without
inferring or assigning approvals. The separately opt-in `--approval-cutoffs`
mode tests hypothetical common cutoffs only on profiles passing the graph
condition; it is not an observed-approval analysis.

The separate Burlington example draws both relations on one election and
reports illustrative AV and absolute AV–MR outcomes for approving the top
one, two or three ranked classes. Those cutoffs never approve unranked
candidates. The illustration does not assign approvals to the corpus.
