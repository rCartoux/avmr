"""Core invariants for the impartial weak-order profile generators."""

import numpy as np
import pytest

from src.impartial_weak_order import (
    _class_count_probabilities,
    fubini_number,
    generate_impartial_weak_order_profile,
    generate_impartial_weak_order_utilities,
    generate_mixture_profile_with_blocs,
    stirling2,
)


def test_known_stirling_and_fubini_numbers():
    assert [stirling2(3, k) for k in range(1, 4)] == [1, 3, 1]
    assert [fubini_number(m) for m in range(1, 5)] == [1, 3, 13, 75]


def test_class_count_probabilities_match_ordered_partitions():
    np.testing.assert_allclose(
        _class_count_probabilities(3),
        np.array([1, 6, 6], dtype=float) / 13,
    )


def test_profile_generation_is_seeded_and_bounded():
    utilities_1, thresholds_1 = generate_impartial_weak_order_profile(
        30, 5, tau=0.2, rng=np.random.default_rng(7),
    )
    utilities_2, thresholds_2 = generate_impartial_weak_order_profile(
        30, 5, tau=0.2, rng=np.random.default_rng(7),
    )

    np.testing.assert_array_equal(utilities_1, utilities_2)
    np.testing.assert_array_equal(thresholds_1, thresholds_2)
    assert utilities_1.shape == (30, 5)
    assert thresholds_1.shape == (30,)
    assert np.all((0 <= utilities_1) & (utilities_1 < 1))
    np.testing.assert_allclose(thresholds_1, 0.2 * utilities_1.sum(axis=1))
    np.testing.assert_array_equal(
        utilities_1,
        generate_impartial_weak_order_utilities(30, 5, rng=np.random.default_rng(7)),
    )


def test_tau_is_required_and_non_negative():
    with pytest.raises(TypeError):
        generate_impartial_weak_order_profile(5, 3, rng=np.random.default_rng(0))
    with pytest.raises(TypeError):
        generate_mixture_profile_with_blocs(5, 3, 2, alpha=1.0, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="tau must be >= 0"):
        generate_impartial_weak_order_profile(5, 3, tau=-0.1, rng=np.random.default_rng(0))


def test_mixture_rows_reconstruct_from_archetypes():
    (
        utilities,
        thresholds,
        archetype_utilities,
        archetype_thresholds,
        bloc_sizes,
        bloc_assignment,
    ) = generate_mixture_profile_with_blocs(
        37, 5, 4, alpha=0.4, tau=0.2, rng=np.random.default_rng(11),
    )

    assert utilities.shape == (37, 5)
    assert thresholds.shape == (37,)
    assert np.all(bloc_sizes >= 1)
    assert bloc_sizes.sum() == 37
    np.testing.assert_array_equal(np.bincount(bloc_assignment, minlength=4), bloc_sizes)
    np.testing.assert_array_equal(utilities, archetype_utilities[bloc_assignment])
    np.testing.assert_array_equal(thresholds, archetype_thresholds[bloc_assignment])


def test_pure_culture_assigns_one_archetype_per_voter():
    result = generate_mixture_profile_with_blocs(
        6, 4, 6, alpha=1.0, tau=0.25, rng=np.random.default_rng(5),
    )
    utilities, thresholds, archetype_u, archetype_t, sizes, assignment = result

    np.testing.assert_array_equal(sizes, np.ones(6, dtype=int))
    np.testing.assert_array_equal(assignment, np.arange(6))
    np.testing.assert_array_equal(utilities, archetype_u)
    np.testing.assert_array_equal(thresholds, archetype_t)


# ---------------------------------------------------------------------------
# Vectorized sampler: exact uniformity over weak orders
# ---------------------------------------------------------------------------


def _restricted_growth_strings(m, k):
    """Every block-label sequence of a partition of m elements into k blocks."""
    def extend(prefix, n_open):
        if len(prefix) == m:
            if n_open == k:
                yield prefix
            return
        for label in range(min(n_open + 1, k)):
            yield from extend(prefix + [label], max(n_open, label + 1))
    yield from extend([0], 1)


@pytest.mark.parametrize("m", range(2, 8))
def test_set_partition_step_probabilities_are_exactly_uniform(m):
    """Each partition into k blocks has probability exactly 1 / S(m, k)."""
    from src.impartial_weak_order import _new_block_probabilities

    for k in range(1, m + 1):
        p = _new_block_probabilities(m, k)
        probabilities = []
        for labels in _restricted_growth_strings(m, k):
            prob, n_open = 1.0, 1
            for i in range(1, m):
                if labels[i] == n_open:
                    prob *= p[i, n_open]
                    n_open += 1
                else:
                    prob *= (1 - p[i, n_open]) / n_open
            probabilities.append(prob)
        assert len(probabilities) == stirling2(m, k)
        np.testing.assert_allclose(probabilities, 1 / stirling2(m, k), rtol=1e-12)


def _chi2_critical(df, z=3.090):
    """Wilson-Hilferty approximation of the chi-square quantile (z = 3.09: p = 1e-3)."""
    return df * (1 - 2 / (9 * df) + z * np.sqrt(2 / (9 * df))) ** 3


@pytest.mark.parametrize("m, n", [(4, 75 * 1000), (5, 541 * 100)])
def test_sampled_weak_orders_are_uniform(m, n):
    """Chi-square goodness of fit over the F_m weak orders (75 for m = 4, 541 for m = 5)."""
    u = generate_impartial_weak_order_utilities(n, m, rng=np.random.default_rng(2026))
    # A weak order is identified by the number of candidates strictly above each one.
    above = (u[:, None, :] > u[:, :, None]).sum(axis=2)
    codes = above @ (m ** np.arange(m))
    _, counts = np.unique(codes, return_counts=True)
    f_m = fubini_number(m)
    assert len(counts) == f_m
    expected = n / f_m
    chi2 = float(((counts - expected) ** 2 / expected).sum())
    assert chi2 < _chi2_critical(f_m - 1)


def test_sampled_class_counts_and_partitions():
    from src.impartial_weak_order import _sample_weak_orders

    m, n = 6, 50_000
    classes, n_classes = _sample_weak_orders(n, m, np.random.default_rng(3))
    # Every voter's classes are exactly 0, ..., k - 1 (each class nonempty).
    for k in range(1, m + 1):
        rows = classes[n_classes == k]
        assert np.all(np.sort(rows, axis=1).max(axis=1) == k - 1)
        present = np.zeros((len(rows), k), dtype=bool)
        np.put_along_axis(present, rows, True, axis=1)
        assert present.all()
    # Class counts follow k! S(m, k) / F_m.
    observed = np.bincount(n_classes, minlength=m + 1)[1:]
    expected = n * _class_count_probabilities(m)
    chi2 = float(((observed - expected) ** 2 / expected).sum())
    assert chi2 < _chi2_critical(m - 1)


def test_utilities_follow_the_sampled_classes():
    from src.impartial_weak_order import _decreasing_levels

    rng = np.random.default_rng(4)
    n_classes = rng.integers(1, 8, size=500)
    levels = _decreasing_levels(n_classes, 7, rng)
    for row, k in zip(levels, n_classes):
        assert np.all(np.diff(row[:k]) < 0) and np.all((0 <= row[:k]) & (row[:k] < 1))
        assert np.all(row[k:] == -1)
