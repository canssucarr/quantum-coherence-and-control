import numpy as np
from scipy.stats import binom, binomtest

from qcc.spin.metrology import (
    FIELD_BOUNDS, LR_CUTOFF, SEED, TRUE_FIELD, RamseyDesign, _lr_intervals, fit_fields, log_likelihood,
    synthetic_counts, wilson,
)
from qcc.spin.model import PROTON_GAMMA
from qcc.spin.sequences import ramsey_probability


def _design():
    return RamseyDesign(np.repeat([1.2, 3., 5.], 2), np.tile([0., np.pi / 2], 3), 3.8)


def test_probability_matches_independent_spin_sequence():
    design = _design()
    underlying = np.array([
        ramsey_probability(PROTON_GAMMA * TRUE_FIELD, t, phase, tphi=design.t2_ms)
        for t, phase in zip(design.times, design.phases, strict=True)
    ])
    readout = (1 - design.readout_contrast) / 2 + design.readout_contrast * underlying
    np.testing.assert_allclose(design.probability(TRUE_FIELD), readout, rtol=0, atol=2e-15)


def test_binomial_likelihood_uses_exact_endpoints_and_matches_scipy():
    count, shots, p = np.array([0, 2, 4]), np.array([5, 6, 4]), np.array([0., .34, 1.])
    combinatorial = binom.logpmf(count, shots, .5) - shots * np.log(.5)
    np.testing.assert_allclose(log_likelihood(count, shots, p),
                               np.sum(binom.logpmf(count, shots, p) - combinatorial))
    assert log_likelihood(np.array([1]), np.array([1]), np.array([0.])) == -np.inf


def test_wilson_bounds_match_scipy_including_endpoints():
    counts, shots = np.array([0, 3, 60]), 60
    expected = [binomtest(int(count), shots).proportion_ci(method="wilson") for count in counts]
    lower, upper = wilson(counts, shots)
    np.testing.assert_allclose(np.column_stack((lower, upper)), expected, atol=1e-15, rtol=0)
    assert lower[0] == 0 and upper[-1] == 1
    assert all(isinstance(limit, float) for limit in wilson(3, shots))


def test_synthetic_counts_are_seeded_and_have_binomial_moments():
    design = _design()
    trials, shots = 20000, 20
    counts = synthetic_counts(design, TRUE_FIELD, shots, trials, np.random.default_rng(SEED))
    copy = synthetic_counts(design, TRUE_FIELD, shots, trials, np.random.default_rng(SEED))
    np.testing.assert_array_equal(counts, copy)
    p = design.probability(TRUE_FIELD)
    standard_error = np.sqrt(shots * p * (1-p) / trials)
    assert np.all(np.abs(counts.mean(axis=0) - shots*p) < 6 * standard_error)
    np.testing.assert_allclose(counts.var(axis=0, ddof=1), shots*p*(1-p), rtol=.06)


def test_single_cosine_has_aliases_but_short_quadrature_pair_distinguishes_them():
    design = _design()
    single = RamseyDesign(np.array([5.]), np.array([0.]), design.t2_ms)
    single_period = 2 * np.pi / (5 * PROTON_GAMMA)
    alias = single_period - TRUE_FIELD
    assert FIELD_BOUNDS[0] < alias < FIELD_BOUNDS[1]
    np.testing.assert_allclose(single.probability(alias), single.probability(TRUE_FIELD), atol=2e-15)
    assert np.linalg.norm(design.probability(alias)[:2]-design.probability(TRUE_FIELD)[:2]) > .05


def test_classical_fisher_matches_finite_difference():
    design = _design()
    probes = np.array([-3.6, 0, 1.65, 4.2])
    step = 1e-5
    slope = (design.probability(probes + step) - design.probability(probes - step)) / (2 * step)
    p = design.probability(probes)
    shots = np.array([10, 20, 40, 50, 60, 90])
    numerical = np.sum(shots * slope**2 / (p * (1-p)), axis=-1)
    np.testing.assert_allclose(design.fisher(probes, shots), numerical, atol=1e-8, rtol=1e-8)


def test_mle_recovers_field_and_is_stable_under_grid_refinement():
    design = _design()
    shots = 200000
    balanced_counts = np.round(shots * design.probability(TRUE_FIELD)).astype(int)
    coarse, _ = fit_fields(balanced_counts, shots, design, points=401)
    fine, _ = fit_fields(balanced_counts, shots, design, points=1601)
    np.testing.assert_allclose(fine, TRUE_FIELD, atol=2e-5, rtol=0)
    np.testing.assert_allclose(fine, coarse, atol=2e-7, rtol=0)


def test_mle_refines_the_first_and_last_search_cells():
    fields = np.array([-4.998, 4.998])
    shots = 100_000_000
    design = _design()
    counts = np.rint(shots * design.probability(fields)).astype(int)
    estimates, _ = fit_fields(counts, shots, design)
    np.testing.assert_allclose(estimates, fields, atol=2e-7, rtol=0)


def test_lr_interval_survives_a_plot_grid_with_no_accepted_samples():
    field, shots = 1.6513, 100_000_000
    design = _design()
    counts = np.rint(shots * design.probability(field)).astype(int)
    _, maximum = fit_fields(counts, shots, design)
    grid = np.linspace(*FIELD_BOUNDS, 2401)
    scores = log_likelihood(counts, shots, design.probability(grid))
    assert scores.max() < maximum[0] - LR_CUTOFF / 2

    [interval] = _lr_intervals(grid, scores, maximum[0], counts, shots, design)
    assert interval[0] < field < interval[1]
    np.testing.assert_allclose(
        2 * (maximum[0] - log_likelihood(counts, shots, design.probability(interval))),
        LR_CUTOFF, atol=2e-5, rtol=0,
    )


def test_repeated_estimation_uncertainty_in_regular_regime():
    design = _design()
    shots, trials = 150, 480
    counts = synthetic_counts(design, TRUE_FIELD, shots, trials, np.random.default_rng([SEED, 83]))
    estimates, optimum = fit_fields(counts, shots, design)
    error = estimates - TRUE_FIELD
    cr_sigma = 1 / np.sqrt(design.fisher(TRUE_FIELD, shots))
    statistic = 2 * (optimum - log_likelihood(counts, shots, design.probability(TRUE_FIELD)))
    coverage = np.mean(statistic <= LR_CUTOFF)
    # Wide acceptance permits Monte Carlo variability and the finite-sample bias correction.
    assert abs(np.mean(error)) < 5 * cr_sigma / np.sqrt(trials)
    assert 0.83 < np.std(error, ddof=1) / cr_sigma < 1.17
    assert .90 < coverage < .99
