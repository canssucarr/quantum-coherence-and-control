from importlib.util import find_spec

import numpy as np
import pytest

from qcc.collective.model import (
    BRIGHT, DARK, EE, EG, GE, GG, N, N1, N2, S1, S2, evolve_two,
    observable, populations, two_emitters,
)


def test_tensor_basis_and_collective_selection_rules():
    np.testing.assert_array_equal(S1 @ EE, GE)
    np.testing.assert_array_equal(S2 @ EE, EG)
    np.testing.assert_allclose([np.vdot(BRIGHT, BRIGHT), np.vdot(DARK, DARK), np.vdot(BRIGHT, DARK)],
                               [1, 1, 0], atol=1e-15)
    np.testing.assert_allclose((S1 + S2) @ BRIGHT, np.sqrt(2) * GG)
    np.testing.assert_array_equal((S1 + S2) @ DARK, np.zeros(4))


@pytest.mark.parametrize("correlation,independent", [(1, 0), (0, 0), (1, .15), (.65, .08), (-.4, 0)])
def test_localized_excitation_analytic(correlation, independent):
    times = np.linspace(0, 5, 151)
    rho, counts = evolve_two(times, EG, correlation=correlation, independent=independent)
    bright_rate, dark_rate = 1 + independent + correlation, 1 + independent - correlation
    bright, dark = .5 * np.exp(-bright_rate * times), .5 * np.exp(-dark_rate * times)
    np.testing.assert_allclose(populations(rho).T, [bright, dark, 1-bright-dark], atol=2e-10)
    coherence = np.einsum("i,tij,j->t", BRIGHT.conj(), rho, DARK)
    np.testing.assert_allclose(coherence, .5 * np.exp(-(1+independent) * times), atol=2e-10)
    np.testing.assert_allclose(counts, 1 - bright - dark, atol=2e-10)


def test_bright_and_dark_in_pure_collective_bath():
    times = np.linspace(0, 7, 100)
    bright, emitted = evolve_two(times, BRIGHT)
    np.testing.assert_allclose(populations(bright)[:, 0], np.exp(-2 * times), atol=2e-10)
    np.testing.assert_allclose(emitted, 1-np.exp(-2*times), atol=2e-10)
    dark, emitted = evolve_two(times, DARK)
    np.testing.assert_allclose(populations(dark)[:, 1], 1, atol=1e-13)
    np.testing.assert_allclose(emitted, 0, atol=1e-13)


def test_fully_inverted_independent_decay():
    times = np.linspace(0, 5, 151)
    rho, counts = evolve_two(times, EE, collective=0, independent=.7)
    np.testing.assert_allclose(observable(rho, N1), np.exp(-.7*times), atol=2e-10)
    np.testing.assert_allclose(observable(rho, N2), np.exp(-.7*times), atol=2e-10)
    np.testing.assert_allclose(counts, 2*(1-np.exp(-.7*times)), atol=2e-10)


def test_closed_evolution_conserves_excitation():
    times = np.linspace(0, 5, 151)
    rho, counts = evolve_two(times, DARK, collective=0, mismatch=1.1)
    np.testing.assert_allclose(observable(rho, N), 1, atol=2e-10)
    np.testing.assert_allclose(populations(rho)[:, 1], np.cos(.55*times)**2, atol=2e-10)
    np.testing.assert_array_equal(counts, 0)


def test_nonphysical_rates_rejected():
    with pytest.raises(ValueError, match="correlation"):
        two_emitters(correlation=1.01)


def test_combined_channels_preserve_density_and_balance():
    times = np.linspace(0, 12, 101)
    params = dict(collective=.9, correlation=.78, independent=.12,
                  mismatch=.32, imbalance=.24, dephasing=.08)
    initial = (EE + 1j * DARK) / np.sqrt(2)
    tight, counts = evolve_two(times, initial, **params, rtol=1e-11, atol=1e-13)
    loose, _ = evolve_two(times, initial, **params, rtol=1e-6, atol=1e-8)
    medium, _ = evolve_two(times, initial, **params, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(np.trace(tight, axis1=1, axis2=2), 1, atol=2e-12)
    np.testing.assert_allclose(tight, tight.swapaxes(1, 2).conj(), atol=2e-12)
    assert np.linalg.eigvalsh(tight).min() >= -2e-11
    np.testing.assert_allclose(observable(tight, N) + counts, 1.5, atol=2e-12)
    assert np.max(np.abs(medium-tight)) < np.max(np.abs(loose-tight))


@pytest.mark.qutip
def test_independent_qutip_agreement():
    if find_spec("qutip") is None:
        pytest.skip("QuTiP is required for the independent master-equation comparison")
    from qcc.collective.validation import qutip_errors

    assert qutip_errors()["density_vs_qutip"] < 2e-9
