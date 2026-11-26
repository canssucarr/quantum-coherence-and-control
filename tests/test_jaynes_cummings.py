import numpy as np
import pytest

from qcc.atom_photon.model import JaynesCummings, analytic_transfer
from qcc.core import evolve_ivp, evolve_spectral, expectation, pure_density


def test_tensor_basis_and_ladder_matrix_elements():
    model = JaynesCummings(4, 0.8, 1.2)
    excited_two = model.ket(True, 2)
    ground_three = model.ket(False, 3)
    assert np.argmax(np.abs(excited_two)) == 6
    assert np.argmax(np.abs(ground_three)) == 3
    np.testing.assert_allclose(
        model.hamiltonian @ excited_two, 1.2 * excited_two + 0.8 * np.sqrt(3) * ground_three
    )
    np.testing.assert_allclose(np.diag(model.atom_population), [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_allclose(np.diag(model.photon_number), [0, 1, 2, 3, 0, 1, 2, 3])
    np.testing.assert_allclose(np.diag(model.excitation), [0, 1, 2, 3, 1, 2, 3, 4])


@pytest.mark.parametrize("detuning", [-1.2, 0.0, 1.2])
@pytest.mark.parametrize("photons", [0, 1, 2])
def test_transfer_matches_sector_solution(detuning, photons):
    model = JaynesCummings(4, 0.8, detuning)
    times = np.linspace(0.0, 8.0, 201)
    states = evolve_spectral(model.hamiltonian, model.ket(True, photons), times)
    transfer = analytic_transfer(times, model.coupling, detuning, photons)
    partner = model.ket(False, photons + 1)
    np.testing.assert_allclose(np.abs(states @ partner.conj()) ** 2, transfer, atol=2e-14, rtol=0)
    np.testing.assert_allclose(expectation(states, model.atom_population), 1 - transfer, atol=2e-14, rtol=0)
    np.testing.assert_allclose(expectation(states, model.photon_number), photons + transfer, atol=2e-14, rtol=0)


def test_resonant_transfer_preserves_amplitude_and_phase():
    model = JaynesCummings(2, 0.7, 0.0)
    times = [0.0, np.pi / 1.4, np.pi / 0.7]
    vacuum = model.ket(False, 0)
    excited = model.ket(True, 0)
    photon = model.ket(False, 1)
    initial = (vacuum + excited) / np.sqrt(2)
    expected = np.array([initial, (vacuum - 1j * photon) / np.sqrt(2), (vacuum - excited) / np.sqrt(2)])
    states = evolve_spectral(model.hamiltonian, initial, times)
    np.testing.assert_allclose(states, expected, atol=2e-14, rtol=0)


@pytest.mark.parametrize("detuning", [0.0, 1.2])
def test_zero_coupling_has_no_population_transfer(detuning):
    model = JaynesCummings(2, 0.0, detuning)
    times = np.linspace(0.0, 8.0, 20)
    excited = model.ket(True, 0)
    states = evolve_spectral(model.hamiltonian, excited, times)
    expected = np.exp(-1j * detuning * times[:, None]) * excited
    np.testing.assert_allclose(states, expected, atol=2e-14, rtol=0)
    np.testing.assert_array_equal(analytic_transfer(times, 0.0, detuning), np.zeros_like(times))


def test_density_matrix_and_excitation_conservation_with_sector_coherence():
    model = JaynesCummings(4, 0.8, 1.2)
    initial = (model.ket(False, 0) + 2j * model.ket(True, 1)) / np.sqrt(5)
    times = np.linspace(0.0, 8.0, 201)
    states = evolve_spectral(model.hamiltonian, initial, times)
    rho = pure_density(states)
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1, atol=2e-14, rtol=0)
    np.testing.assert_allclose(rho, rho.conj().swapaxes(1, 2), atol=2e-14, rtol=0)
    np.testing.assert_allclose(np.trace(rho, axis1=1, axis2=2), 1, atol=2e-14, rtol=0)
    assert np.min(np.linalg.eigvalsh(rho)) >= -2e-14
    np.testing.assert_allclose(expectation(states, model.excitation), 8 / 5, atol=2e-14, rtol=0)
    np.testing.assert_allclose(
        model.hamiltonian @ model.excitation, model.excitation @ model.hamiltonian, atol=2e-14, rtol=0
    )


def test_fock_cutoff_keeps_complete_excitation_pair():
    times = np.array([0.0, np.pi / (1.6 * np.sqrt(3))])
    populations = []
    for cutoff in (3, 4, 7):
        model = JaynesCummings(cutoff, 0.8, 0.0)
        states = evolve_spectral(model.hamiltonian, model.ket(True, 2), times)
        populations.append(expectation(states, model.atom_population))
    np.testing.assert_allclose(populations[0], [1.0, 1.0], atol=2e-14, rtol=0)
    np.testing.assert_allclose(populations[1], [1.0, 0.0], atol=2e-14, rtol=0)
    np.testing.assert_allclose(populations[1], populations[2], atol=2e-14, rtol=0)


def test_scientific_solvers_agree_on_complex_state_trajectory():
    model = JaynesCummings(4, 0.8, -1.2)
    initial = (model.ket(False, 0) - 1j * model.ket(True, 1)) / np.sqrt(2)
    times = np.linspace(0.0, 12.0, 151)
    exact = evolve_spectral(model.hamiltonian, initial, times)
    numerical = evolve_ivp(model.hamiltonian, initial, times, rtol=1e-11, atol=1e-13)
    np.testing.assert_allclose(numerical, exact, atol=5e-9, rtol=0)
