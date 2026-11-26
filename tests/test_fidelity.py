import numpy as np
from scipy.integrate import quad
from scipy.linalg import expm

from qcc.atom_photon.fidelity import summarize_transfer, transfer_metrics
from qcc.atom_photon.model import JaynesCummings
from qcc.atom_photon.open_model import collapse_operators, sector_amplitudes
from qcc.core import evolve_lindblad, pure_density


def test_closed_resonant_swap_requires_known_phase_correction():
    weights = np.linspace(0.0, 1.0, 11)
    unconditional, conditional, success = transfer_metrics(weights, 0.0, -1j)
    np.testing.assert_allclose([unconditional, conditional, success], 1.0, atol=5e-15)
    raw, _, _ = transfer_metrics(0.5, 0.0, -1j, compensate=False)
    np.testing.assert_allclose(raw, 0.5, atol=5e-15)


def test_fidelity_against_full_density_and_independent_no_jump_propagation():
    model = JaynesCummings(2, 1.0, 1.1)
    kappa, gamma, time = 0.7, 0.2, 1.3
    alpha, beta = np.sqrt(0.67), np.sqrt(0.33) * np.exp(0.41j)
    initial = alpha * model.ket(False, 0) + beta * model.ket(True, 0)
    target = np.array([alpha, beta])
    collapse = collapse_operators(model, kappa, gamma)
    density, _ = evolve_lindblad(
        model.hamiltonian, pure_density(initial), [time], collapse,
    )
    atom, photon = sector_amplitudes(time, model.coupling, model.detuning, kappa, gamma)
    phase = np.diag([1.0, np.exp(-1j * np.angle(photon))])

    # Reshape as (atom ket, cavity ket, atom bra, cavity bra) and trace over the atom.
    cavity = np.trace(density[0].reshape(2, 2, 2, 2), axis1=0, axis2=2)
    expected_fidelity = np.vdot(target, phase @ cavity @ phase.conj().T @ target).real
    expected_raw = np.vdot(target, cavity @ target).real

    generator = -1j * model.hamiltonian - sum(c.conj().T @ c for c in collapse) / 2
    conditional_state = expm(time * generator) @ initial
    success = np.vdot(conditional_state, conditional_state).real
    conditional_density = pure_density(conditional_state / np.sqrt(success))
    conditional_cavity = np.trace(conditional_density.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    expected_conditional = np.vdot(
        target, phase @ conditional_cavity @ phase.conj().T @ target
    ).real
    actual = transfer_metrics(abs(beta)**2, atom, photon)
    uncorrected, _, _ = transfer_metrics(abs(beta)**2, atom, photon, compensate=False)
    np.testing.assert_allclose(actual, (expected_fidelity, expected_conditional, success),
                               atol=2e-10, rtol=0.0)
    np.testing.assert_allclose(uncorrected, expected_raw, atol=2e-10, rtol=0.0)


def test_average_and_worst_case_formulas_include_state_dependent_postselection():
    # With the atom back in |g>, unequal vacuum and photon amplitudes still filter inputs.
    atom, photon = 0.0, -0.45j
    summary = summarize_transfer(atom, photon)
    uniform = quad(lambda p: transfer_metrics(p, atom, photon)[0], 0.0, 1.0)[0]

    def accepted_fidelity(weight):
        _, conditional, success = transfer_metrics(weight, atom, photon)
        return conditional * success

    accepted_integral = quad(accepted_fidelity, 0.0, 1.0)[0]
    success_integral = quad(lambda p: transfer_metrics(p, atom, photon)[2], 0.0, 1.0)[0]
    np.testing.assert_allclose(summary["unconditional_haar_average"], uniform, atol=5e-15)
    np.testing.assert_allclose(summary["no_jump_accepted_haar_average"],
                               accepted_integral / success_integral, atol=5e-15)
    np.testing.assert_allclose(summary["unconditional_worst_case"], abs(photon)**2, atol=5e-15)
    assert 0 < summary["no_jump_worst_fidelity_excited_weight"] < 1
    assert summary["no_jump_conditional_worst_case"] < 1
    # The optimum of this phase-corrected pure-state filter has a closed form.
    np.testing.assert_allclose(summary["no_jump_conditional_worst_case"],
                               4 * abs(photon) / (1 + abs(photon))**2, atol=5e-15)
