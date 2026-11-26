from importlib.util import find_spec

import numpy as np
import pytest

from qcc.atom_photon.model import JaynesCummings
from qcc.atom_photon.open_model import asymptotic_cavity_yield, collapse_operators
from qcc.atom_photon.open_validation import (
    THRESHOLDS,
    asymptotic_metrics,
    comparison_metrics,
    cutoff_metrics,
    limit_metrics,
    tolerance_metrics,
)
from qcc.core import evolve_lindblad, pure_density


@pytest.fixture(scope="module")
def trajectories():
    return comparison_metrics(include_qutip=False)


@pytest.fixture(scope="module")
def analytical_limits():
    return limit_metrics()


def test_density_physicality(trajectories):
    limit = THRESHOLDS["physicality_abs_error"]
    for case in trajectories:
        errors = case["density_errors"]
        assert errors["trace_max_abs"] <= limit
        assert errors["hermiticity_max_abs"] <= limit
        assert errors["minimum_eigenvalue"] >= -limit


def test_channel_probability_conservation(trajectories):
    limit = THRESHOLDS["physicality_abs_error"]
    for case in trajectories:
        errors = case["flux_errors"]
        assert errors["channel_balance_max_abs"] <= limit
        assert errors["ground_growth_vs_flux_max_abs"] <= limit
        assert errors["minimum_yield_increment"] >= -limit


@pytest.mark.qutip
def test_full_trajectory_agrees_with_independent_qutip():
    if find_spec("qutip") is None:
        pytest.skip("QuTiP is unavailable. Install the project with the validation extra.")
    for case in comparison_metrics():
        assert case["density_errors"]["vs_qutip_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_full_and_reduced_density_and_channel_yields_agree(trajectories):
    for case in trajectories:
        assert case["density_errors"]["vs_reduced_max_abs"] <= THRESHOLDS["dynamics_abs_error"]
        assert case["flux_errors"]["reduced_yields_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_zero_loss_recovers_closed_coherent_state(analytical_limits):
    assert analytical_limits["zero_loss_density_max_abs"] <= THRESHOLDS["dynamics_abs_error"]
    assert analytical_limits["zero_loss_yields_max_abs"] == 0


def test_zero_coupling_has_independent_exponential_decay(analytical_limits):
    assert analytical_limits["zero_coupling_atomic_density_max_abs"] <= THRESHOLDS["dynamics_abs_error"]
    assert analytical_limits["zero_coupling_cavity_density_max_abs"] <= THRESHOLDS["dynamics_abs_error"]
    assert analytical_limits["zero_coupling_yields_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_equal_rates_decay_multiplies_the_closed_doublet(analytical_limits):
    assert analytical_limits["equal_rates_density_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_critical_decay_has_polynomial_times_exponential(analytical_limits):
    assert analytical_limits["critical_photon_population_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_resonant_prediction_zero_coupling_gives_an_identically_empty_cavity():
    from qcc.atom_photon.open_regimes import resonant_prediction

    times = np.linspace(0, 8, 101)
    for kappa, gamma in ((0, 0), (0.5, 0), (0.5, 0.5)):
        photon, peak, discriminant = resonant_prediction(times, 0, kappa, gamma)
        np.testing.assert_array_equal(photon, np.zeros_like(times))
        assert peak == 0.0
        assert discriminant == ((kappa - gamma) / 4)**2


def test_fock_cutoff_for_single_excitation():
    errors = cutoff_metrics()
    assert errors["populations_max_abs"] <= THRESHOLDS["dynamics_abs_error"]
    assert errors["channel_yields_max_abs"] <= THRESHOLDS["dynamics_abs_error"]


def test_refining_ode_tolerances_reduces_density_error():
    errors = [row["density_max_abs"] for row in tolerance_metrics()]
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] <= THRESHOLDS["dynamics_abs_error"]


def test_integrated_channels_recover_analytical_infinite_time_branching():
    for case in asymptotic_metrics():
        assert case["remaining_excitation_abs"] <= THRESHOLDS["asymptotic_abs_error"]
        assert case["integrated_channels_max_abs_error"] <= THRESHOLDS["asymptotic_abs_error"]
        assert case["reduced_cavity_yield_abs_error"] <= THRESHOLDS["asymptotic_abs_error"]
    assert asymptotic_cavity_yield(0, 0, 0.5, 0) == 0
    assert asymptotic_cavity_yield(1, 0, 0, 0) == 0


def test_first_requested_time_can_be_after_zero():
    model = JaynesCummings(2, 0, 0)
    initial = pure_density(model.ket(True, 0))
    collapses = collapse_operators(model, 0, 0.7)
    densities, integrated = evolve_lindblad(model.hamiltonian, initial, [2.0], collapses)
    np.testing.assert_allclose(densities[0, 2, 2], np.exp(-1.4), rtol=0, atol=5e-10)
    assert integrated.shape == (1, 0)
