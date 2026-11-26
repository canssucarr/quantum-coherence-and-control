import numpy as np
import pytest

from qcc.core import evolve_lindblad, pure_density
from qcc.spin.model import GROUND, X, Y, Z, spin_collapses, spin_hamiltonian
from qcc.spin.sequences import echo_bloch, gaussian_detunings, ramsey_probability


def test_ideal_ramsey_phase_shift_and_amplitude():
    detuning = np.linspace(-2, 2, 81)
    waits = np.array([0.0, 1.2, 4.2])[:, None]
    for phase in (0.0, np.pi / 2, 0.61, np.pi):
        for t1, tphi in ((np.inf, np.inf), (8.0, 3.0)):
            contrast = np.exp(-(0.5 / t1 + 1 / tphi) * waits)
            expected = (1 + contrast * np.cos(detuning * waits - phase)) / 2
            np.testing.assert_allclose(
                ramsey_probability(detuning, waits, phase, t1=t1, tphi=tphi),
                expected, atol=2e-15, rtol=0,
            )


def test_gaussian_ensemble_visibility():
    mean, sigma = .3, .45
    times = np.linspace(0, 12, 121)
    phase = .5
    expected = (1 + np.exp(-0.5 * (sigma * times)**2) * np.cos(mean * times - phase)) / 2
    for order, tolerance in ((32, 1e-10), (64, 3e-13)):
        offsets, weights = gaussian_detunings(mean, sigma, order)
        measured = ramsey_probability(offsets, times[:, None], phase) @ weights
        np.testing.assert_allclose(measured, expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize("t1,tphi", [(np.inf, np.inf), (np.inf, 3.1), (5.6, 4.5)])
def test_hahn_refocuses_static_offsets_and_retains_markov_decay(t1, tphi):
    offsets = np.linspace(-5, 5, 51)
    times = np.linspace(0, 12, 81)[:, None]
    signal = echo_bloch(offsets, times, t1=t1, tphi=tphi)[..., 1]
    expected = np.broadcast_to(np.exp(-(0.5 / t1 + 1 / tphi) * times), signal.shape)
    np.testing.assert_allclose(signal, expected, atol=2e-15, rtol=0)


def test_refocusing_area_error_for_static_ensemble():
    offsets, weights = gaussian_detunings(0, .45, 64)
    times = np.linspace(0, 12, 121)
    error = .2
    beta = np.pi * (1 + error)
    static_contrast = np.exp(-0.5 * (.45 * times)**2)
    expected = .5 * (1 - np.cos(beta) - (1 + np.cos(beta)) * static_contrast)
    measured = echo_bloch(offsets, times[:, None], error)[..., 1] @ weights
    np.testing.assert_allclose(measured, expected, atol=3e-13, rtol=0)


def _lindblad_sequence(parts, detuning, t1, tphi):
    rho = pure_density(GROUND)
    jumps = spin_collapses(t1=t1, tphi=tphi)
    for duration, drive, phase in parts:
        trajectory, _ = evolve_lindblad(
            spin_hamiltonian(detuning=detuning, drive=drive, phase=phase),
            rho, [duration], jumps, rtol=1e-12, atol=1e-14,
        )
        rho = trajectory[-1]
    return rho


def test_finite_ramsey_and_echo_against_full_density_evolution():
    drive, detuning, wait, phase = 4.1, -.8, 5.2, 1.3
    t1, tphi, error = 7.1, 4.8, .12
    quarter = np.pi / (2 * drive)
    ramsey = _lindblad_sequence(
        [(quarter, drive, 0), (wait, 0, 0), (quarter, drive, phase)], detuning, t1, tphi,
    )
    echo = _lindblad_sequence(
        [(quarter, drive, 0), (wait/2, 0, 0),
         (2*quarter*(1+error), drive, 0), (wait/2, 0, 0)], detuning, t1, tphi,
    )
    np.testing.assert_allclose(
        ramsey_probability(detuning, wait, phase, drive=drive, t1=t1, tphi=tphi),
        ramsey[1, 1].real, atol=2e-12, rtol=0,
    )
    expected_bloch = [np.trace(echo @ pauli).real for pauli in (X, Y, Z)]
    np.testing.assert_allclose(
        echo_bloch(detuning, wait, error, drive=drive, t1=t1, tphi=tphi),
        expected_bloch, atol=2e-12, rtol=0,
    )
