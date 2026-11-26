"""Cross-check the reduced model used in the robustness and release scans."""

import numpy as np
import pytest

from qcc.collective.model import DARK, evolve_two, populations
from qcc.collective.robustness import _release_trace, _state, _trajectory, reduced_generator


@pytest.mark.parametrize("parameters", [
    {"mismatch": 0.35}, {"imbalance": 0.8}, {"dephasing": 0.12}, {"independent": 0.08},
    {"mismatch": 0.4, "imbalance": 0.3, "dephasing": 0.15, "independent": 0.05},
])
def test_reduced_dark_trajectory_matches_full_density(parameters):
    time = np.linspace(0, 20, 101)
    density, emission = evolve_two(time, DARK, rtol=2e-12, atol=2e-14, **parameters)
    reduced = _trajectory(reduced_generator(**parameters), time)
    np.testing.assert_allclose(reduced[:, :2], populations(density)[:, :2], atol=1e-9, rtol=0)
    np.testing.assert_allclose(reduced[:, 4:].sum(axis=1), emission, atol=1e-9, rtol=0)
    np.testing.assert_allclose(reduced[:, [0, 1, 4, 5]].sum(axis=1), 1, atol=1e-12, rtol=0)


def test_imbalanced_channel_rotates_the_protected_state():
    imbalance = 0.8
    state = _state(reduced_generator(imbalance=imbalance), 60)
    np.testing.assert_allclose(state[1], (1 + imbalance**2)**-2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(state[4], imbalance**2 / (1 + imbalance**2), atol=1e-12, rtol=0)


def test_delayed_release_translates_in_ideal_storage_and_loses_weight_with_local_decay():
    elapsed = np.array([0., 1., 2., 3., 4., 8.])
    early, late, rate = 1., 5., 0.06
    first = _release_trace(early + elapsed, early, 3, 1, 0)
    second = _release_trace(late + elapsed, late, 3, 1, 0)
    np.testing.assert_allclose(first, second, atol=1e-12, rtol=0)
    first_lossy = _release_trace(early + elapsed, early, 3, 1, rate)
    second_lossy = _release_trace(late + elapsed, late, 3, 1, rate)
    np.testing.assert_allclose(
        second_lossy[:, 4], first_lossy[:, 4] * np.exp(-rate * (late - early)), atol=1e-12, rtol=0,
    )
