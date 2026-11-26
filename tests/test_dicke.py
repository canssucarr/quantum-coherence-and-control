from math import comb

import numpy as np
import pytest

from qcc.collective.dicke import ladder_rates, tensor_validation, trajectory


def test_fully_excited_two_emitter_collective_repeated_rate():
    times = np.linspace(0., 4., 101)
    observed = trajectory(2, "fully_inverted", "collective", times)
    exponential = np.exp(-2. * times)
    np.testing.assert_allclose(observed.populations[:, 2], exponential, atol=1e-10, rtol=0)
    np.testing.assert_allclose(observed.populations[:, 1], 2 * times * exponential, atol=1e-10, rtol=0)
    np.testing.assert_allclose(observed.intensity, 2 * (1 + 2 * times) * exponential, atol=1e-10, rtol=0)
    assert observed.peak_tau == 0.


@pytest.mark.parametrize("emitters", [2, 5, 8])
def test_independent_count_distribution_is_binomial(emitters):
    times = np.linspace(0., 4., 81)
    observed = trajectory(emitters, "fully_inverted", "independent", times)
    survival = np.exp(-times)
    expected = np.stack([
        comb(emitters, k) * survival**k * (1 - survival)**(emitters-k)
        for k in range(emitters + 1)
    ], axis=1)
    np.testing.assert_allclose(observed.populations, expected, atol=1e-10, rtol=0)
    np.testing.assert_allclose(observed.remaining, emitters * survival, atol=1e-10, rtol=0)
    np.testing.assert_allclose(observed.remaining + observed.emitted, emitters, atol=1e-12, rtol=0)


def test_localized_collective_population_is_trapped_in_dark_sector():
    result = trajectory(8, "localized_one", "collective", [0., 2., 8.])
    assert result.peak_intensity == 1.
    assert result.emitted[-1] == pytest.approx(1 / 8, abs=1e-12)
    assert result.remaining[-1] == pytest.approx(7 / 8, abs=1e-12)


def test_closed_form_ladder_bound_and_initial_intensity_slope():
    for emitters in range(2, 9):
        rates = ladder_rates(emitters, collective=True)
        assert np.max(rates) == (emitters + 1)**2 // 4
        assert rates[-1] * (rates[-2] - rates[-1]) == emitters * (emitters - 2)
        result = trajectory(emitters, "fully_inverted", "collective", np.linspace(0., 8., 401))
        assert emitters <= result.peak_intensity <= np.max(rates)
        if emitters > 2:
            assert 0. < result.peak_tau < 1.


def test_tensor_and_reduced_emission_agree():
    assert max(tensor_validation().values()) < 5e-9
