from importlib.util import find_spec

import numpy as np
import pytest

from qcc.core import evolve_lindblad, evolve_spectral, pure_density
from qcc.spin.model import EXCITED, GROUND, X, Y, Z, bloch, rotation, spin_collapses, spin_hamiltonian


def test_pauli_algebra_and_rotation():
    np.testing.assert_allclose(X @ Y, 1j*Z)
    for pauli in (X, Y, Z):
        np.testing.assert_array_equal(pauli @ pauli, np.eye(2))
    unitary = rotation(.7, .2)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(2), atol=2e-15)
    np.testing.assert_allclose(rotation(np.pi) @ GROUND, -1j*EXCITED, atol=2e-15)
    np.testing.assert_allclose(bloch(pure_density(rotation(np.pi/2) @ GROUND)), [0, -1, 0], atol=2e-15)


def test_zero_noise_matches_unitary_and_preserves_ket_norm():
    h = spin_hamiltonian(.38, .8, .4)
    times = np.linspace(0, 8, 181)
    initial = rotation(.47, .2) @ GROUND
    states = evolve_spectral(h, initial, times)
    rho, _ = evolve_lindblad(h, pure_density(initial), times, spin_collapses())
    np.testing.assert_allclose(np.linalg.norm(states, axis=-1), 1, atol=2e-15)
    np.testing.assert_allclose(rho, pure_density(states), atol=3e-10, rtol=0)
    with pytest.raises(ValueError):
        spin_collapses(0, 1)


@pytest.mark.qutip
def test_driven_density_and_tolerance_vs_qutip():
    if find_spec("qutip") is None:
        pytest.skip("QuTiP is required for the independent spin trajectory comparison")
    from qcc.spin.validation import metrics, passes

    assert passes(metrics())
