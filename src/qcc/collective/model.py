"""Two emitters in the order |gg>, |ge>, |eg>, |ee>."""

import numpy as np

from qcc.core import basis, evolve_lindblad, pure_density

GG, GE, EG, EE = (basis(4, i) for i in range(4))
BRIGHT = (EG + GE) / np.sqrt(2)
DARK = (EG - GE) / np.sqrt(2)
LOWERING = np.array([[0, 1], [0, 0]], dtype=float)
S1 = np.kron(LOWERING, np.eye(2))
S2 = np.kron(np.eye(2), LOWERING)
N1 = S1.T @ S1
N2 = S2.T @ S2
N = N1 + N2


def two_emitters(*, collective=1.0, correlation=1.0, independent=0.0,
                 mismatch=0.0, imbalance=0.0, dephasing=0.0):
    """Build the Hamiltonian, collapses, and total radiative flux operator.

    Collective and independent are single-site population decay rates.
    Correlation parametrizes the off-diagonal bath covariance. Imbalance
    changes coupling amplitudes at fixed total collective decay strength.
    Dephasing is the decay rate of an isolated emitter's optical coherence.
    """
    if not np.all(np.isfinite([collective, correlation, independent, mismatch, imbalance, dephasing])):
        raise ValueError("emitter parameters must be finite")
    if min(collective, independent, dephasing) < 0 or abs(correlation) > 1 or abs(imbalance) > 1:
        raise ValueError("rates must be nonnegative, with correlation and imbalance in [-1, 1]")

    weights = np.array([1 + imbalance, 1 - imbalance]) / np.hypot(1, imbalance)
    # Diagonalize the correlation matrix before applying the site weights.
    # Its eigenvalues are 1 ± correlation, so complete positivity is explicit.
    even = np.sqrt(collective * (1 + correlation) / 2) * (weights[0] * S1 + weights[1] * S2)
    odd = np.sqrt(collective * (1 - correlation) / 2) * (weights[0] * S1 - weights[1] * S2)
    local = (np.sqrt(independent) * S1, np.sqrt(independent) * S2)
    radiative = tuple(jump for jump in (even, odd, *local) if np.any(jump))
    flux = sum((jump.T @ jump for jump in radiative), start=np.zeros((4, 4)))
    phase_noise = ()
    if dephasing > 0:
        phase_noise = tuple(np.sqrt(dephasing / 2) * (np.eye(4) - 2 * nj) for nj in (N1, N2))
    return mismatch * (N1 - N2) / 2, (*radiative, *phase_noise), flux


def evolve_two(times, initial, *, rtol=1e-10, atol=1e-12, **parameters):
    """Evolve a two-emitter ket or density, integrating only radiative jumps."""
    hamiltonian, collapses, flux = two_emitters(**parameters)
    initial = np.asarray(initial)
    if initial.ndim == 1:
        initial = pure_density(initial)
    rho, counts = evolve_lindblad(
        hamiltonian, initial, times, collapses, rtol=rtol, atol=atol, fluxes=(flux,)
    )
    return rho, counts[:, 0]


def observable(densities, operator):
    """Real expectation of a Hermitian observable in density matrices."""
    return np.einsum("...ij,ji->...", densities, operator).real


def populations(densities):
    """Return one-excitation bright, dark, and joint-ground populations."""
    return np.stack(
        [observable(densities, pure_density(ket)) for ket in (BRIGHT, DARK, GG)], axis=-1
    )
