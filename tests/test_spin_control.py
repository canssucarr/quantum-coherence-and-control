import numpy as np
import pytest
from scipy.linalg import expm

from qcc.core import evolve_ivp, evolve_lindblad, pure_density
from qcc.spin.control import (
    PLUS_X, channel_gate_fidelity, gaussian_ensemble_contrast, rabi_probability,
    unitary_pulse_metrics,
)
from qcc.spin.model import (
    EXCITED, GROUND, PROTON_GAMMA, X, Y, Z, bloch, rotation, spin_collapses, spin_hamiltonian,
)


def test_pauli_algebra_spin_rotations_and_norm():
    for pauli in (X, Y, Z):
        np.testing.assert_allclose(pauli @ pauli, np.eye(2))
    np.testing.assert_allclose(X @ Y - Y @ X, 2j * Z)
    for phase, pauli in ((0., X), (np.pi/2, Y)):
        unitary = rotation(np.pi/3, phase=phase)
        np.testing.assert_allclose(unitary, expm(-1j*np.pi*pauli/6), atol=1e-14)
        np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(2), atol=1e-14)
    np.testing.assert_allclose(bloch(pure_density(rotation(np.pi/2) @ GROUND)), [0, -1, 0], atol=1e-14)
    np.testing.assert_allclose(bloch(pure_density(rotation(np.pi/2, phase=np.pi/2) @ GROUND)),
                               [1, 0, 0], atol=1e-14)
    np.testing.assert_allclose(rotation(np.pi) @ GROUND, -1j*EXCITED, atol=1e-14)


def test_larmor_frequency_and_analytic_bloch_vector():
    b = 3.8
    times = np.linspace(0, 10, 161)
    omega = PROTON_GAMMA*b
    trajectory = evolve_ivp(spin_hamiltonian(detuning=-omega), PLUS_X, times)
    measured = bloch(pure_density(trajectory))
    np.testing.assert_allclose(measured[:, 0], np.cos(omega*times), atol=5e-10)
    np.testing.assert_allclose(measured[:, 1], -np.sin(omega*times), atol=5e-10)
    np.testing.assert_allclose(measured[:, 2], 0, atol=5e-10)
    np.testing.assert_allclose(np.linalg.norm(trajectory, axis=1), 1, atol=5e-10)


@pytest.mark.parametrize("detuning", (0., .9, -1.3))
def test_rabi_probability_agrees_with_direct_density_evolution(detuning):
    times = np.linspace(0, 6, 151)
    drive = 1.18
    observed, _ = evolve_lindblad(spin_hamiltonian(detuning=detuning, drive=drive, phase=.37),
                                 pure_density(GROUND), times, spin_collapses())
    frequency = np.hypot(drive, detuning)
    expected = (drive / frequency * np.sin(.5*frequency*times))**2
    np.testing.assert_allclose(observed[:, 1, 1], expected, atol=5e-10)
    np.testing.assert_allclose(rabi_probability(times, drive, detuning), expected, atol=1e-14)


def test_unitary_gate_metric_matches_cardinal_channel_and_exposes_phase_error():
    inversion, fidelity = unitary_pulse_metrics(np.pi, 1., 0., np.pi/2)
    assert inversion == pytest.approx(1.)
    assert fidelity == pytest.approx(1/3)
    for duration, drive, detuning, phase in ((np.pi, 1., 0., np.pi/2), (2.7, 1.1, -.37, .72)):
        assert channel_gate_fidelity(duration, drive, detuning, phase) == pytest.approx(
            unitary_pulse_metrics(duration, drive, detuning, phase)[1], abs=5e-10,
        )


@pytest.mark.parametrize("t1,tphi", ((np.inf, np.inf), (8., np.inf), (np.inf, 12.), (8., 12.)))
def test_longitudinal_and_transverse_decay_with_physical_density(t1, tphi):
    times = np.linspace(0, 12, 151)
    hamiltonian = spin_hamiltonian(detuning=.6)
    channels = spin_collapses(t1=t1, tphi=tphi)
    longitudinal = evolve_lindblad(hamiltonian, pure_density(EXCITED), times, channels)[0]
    transverse = evolve_lindblad(hamiltonian, pure_density(PLUS_X), times, channels)[0]
    np.testing.assert_allclose(longitudinal[:, 1, 1], np.exp(-times/t1), atol=5e-10)
    transverse_rate = .5/t1 + 1/tphi
    expected = .5 * np.exp((-transverse_rate-.6j)*times)
    np.testing.assert_allclose(transverse[:, 0, 1], expected, atol=5e-10)
    np.testing.assert_allclose(np.trace(transverse, axis1=1, axis2=2), 1, atol=1e-12)
    np.testing.assert_allclose(transverse, np.swapaxes(transverse.conj(), 1, 2), atol=1e-12)
    assert np.min(np.linalg.eigvalsh(transverse)) >= -2e-10


def test_quadrature_recovers_static_gaussian_line_shape_and_t2star():
    sigma = .45
    t2star = np.sqrt(2)/sigma
    times = np.r_[np.linspace(0, 12, 121), t2star]
    quads = gaussian_ensemble_contrast(times, sigma)
    np.testing.assert_allclose(quads, np.exp(-.5*(sigma*times)**2), atol=2e-14)
    assert quads[-1] == pytest.approx(np.exp(-1))
