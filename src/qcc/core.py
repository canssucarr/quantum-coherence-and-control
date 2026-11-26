"""Finite-dimensional operators and independent quantum propagators."""

import operator

import numpy as np
from scipy.integrate import solve_ivp


def basis(dimension, index):
    """Return a normalized basis ket as a one-dimensional complex array."""
    dimension, index = operator.index(dimension), operator.index(index)
    if not 0 <= index < dimension:
        raise ValueError("basis index must lie within the Hilbert space")
    ket = np.zeros(dimension, dtype=complex)
    ket[index] = 1
    return ket


def destroy(levels):
    """Return the Fock-space annihilation operator for n = 0, ..., levels-1."""
    levels = operator.index(levels)
    if levels < 1:
        raise ValueError("at least one Fock level is required")
    return np.diag(np.sqrt(np.arange(1, levels, dtype=float)), k=1)


def pure_density(states):
    """Construct |psi><psi| from a ket or an array of row-stacked kets."""
    states = np.asarray(states)
    return states[..., :, None] * states[..., None, :].conj()


def expectation(states, operator_matrix):
    """Return the real expectation of a Hermitian observable in each ket."""
    states = np.asarray(states)
    return np.einsum("...i,ij,...j->...", states.conj(), operator_matrix, states).real


def _evolution_inputs(hamiltonian, initial, times):
    initial = np.asarray(initial, dtype=complex)
    if initial.ndim != 1 or np.shape(hamiltonian) != (initial.size, initial.size):
        raise ValueError("a square Hamiltonian and matching one-dimensional ket are required")
    hamiltonian, times = _hamiltonian_and_times(hamiltonian, times)
    if not np.all(np.isfinite(initial)) or not np.isclose(
        np.linalg.norm(initial), 1, rtol=0, atol=1e-12
    ):
        raise ValueError("the initial ket must be finite and normalized")
    return hamiltonian, initial, times


def _hamiltonian_and_times(hamiltonian, times):
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    times = np.asarray(times, dtype=float)
    if (
        hamiltonian.ndim != 2 or not hamiltonian.size
        or hamiltonian.shape[0] != hamiltonian.shape[1]
        or not np.all(np.isfinite(hamiltonian))
        or not np.allclose(hamiltonian, hamiltonian.conj().T, rtol=1e-13, atol=1e-13)
    ):
        raise ValueError("the Hamiltonian must be square, finite, and Hermitian")
    if (
        times.ndim != 1
        or not times.size
        or not np.all(np.isfinite(times))
        or times[0] < 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("times must be finite, nonnegative, and strictly increasing")
    return hamiltonian, times


def evolve_spectral(hamiltonian, initial, times):
    """Apply exp(-i H t) to the t=0 ket using a Hermitian eigendecomposition.

    H is expressed in angular-frequency units with hbar divided out.
    Each row of the returned array is a ket at one requested time.
    """
    hamiltonian, initial, times = _evolution_inputs(hamiltonian, initial, times)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    coefficients = eigenvectors.conj().T @ initial
    phases = np.exp(-1j * np.outer(times, eigenvalues))
    return (phases * coefficients) @ eigenvectors.T


def evolve_ivp(hamiltonian, initial, times, *, rtol=1e-10, atol=1e-12):
    """Integrate dpsi/dt = -i H psi from t=0 with adaptive DOP853."""
    hamiltonian, initial, times = _evolution_inputs(hamiltonian, initial, times)
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError("rtol and atol must be finite and positive")
    if times[-1] == 0:
        return initial[None, :]

    def derivative(_time, state):
        return -1j * (hamiltonian @ state)

    solution = solve_ivp(
        derivative, (0.0, times[-1]), initial, t_eval=times,
        method="DOP853", rtol=rtol, atol=atol,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.T


def evolve_lindblad(
    hamiltonian, initial, times, collapses, *, rtol=1e-10, atol=1e-12, fluxes=()
):
    """Integrate the matrix Lindblad equation and optional integrated observables.

    The initial density is specified at t=0. Each flux is a Hermitian
    observable F, integrated by appending dI/dt = Tr(F rho) to the ODE.
    Returns arrays with shapes (nt, d, d) and (nt, n_fluxes). No projection,
    renormalization, or positivity correction is applied to the trajectory.
    """
    hamiltonian, times = _hamiltonian_and_times(hamiltonian, times)
    initial = np.asarray(initial, dtype=complex)
    if (
        initial.shape != hamiltonian.shape
        or not np.all(np.isfinite(initial))
        or not np.allclose(initial, initial.conj().T, rtol=0, atol=1e-12)
        or abs(np.trace(initial) - 1) > 1e-12
        or np.min(np.linalg.eigvalsh(initial)) < -1e-12
    ):
        raise ValueError("the initial density must be Hermitian, positive, and trace one")
    if not (np.isfinite(rtol) and np.isfinite(atol) and rtol > 0 and atol > 0):
        raise ValueError("rtol and atol must be finite and positive")

    collapses = tuple(np.asarray(c, dtype=complex) for c in collapses)
    fluxes = tuple(np.asarray(f, dtype=complex) for f in fluxes)
    if any(c.shape != initial.shape or not np.all(np.isfinite(c)) for c in (*collapses, *fluxes)):
        raise ValueError("collapse and flux matrices must be finite and match the Hamiltonian")
    if any(not np.allclose(f, f.conj().T, rtol=1e-13, atol=1e-13) for f in fluxes):
        raise ValueError("flux observables must be Hermitian")

    channels = [(c, c.conj().T, c.conj().T @ c) for c in collapses]
    flux_stack = np.asarray(fluxes, dtype=complex).reshape((-1, *initial.shape))

    def derivative(_time, state):
        rho = state[:initial.size].reshape(initial.shape)
        drho = -1j * (hamiltonian @ rho - rho @ hamiltonian)
        for c, adjoint, rate in channels:
            drho += c @ rho @ adjoint - 0.5 * (rate @ rho + rho @ rate)
        rates = np.einsum("fij,ji->f", flux_stack, rho)
        return np.concatenate((drho.ravel(), rates))

    if times[-1] == 0:
        return initial[None, :, :], np.zeros((1, len(fluxes)))
    start = np.concatenate((initial.ravel(), np.zeros(len(fluxes))))
    solution = solve_ivp(
        derivative, (0.0, times[-1]), start, t_eval=times,
        method="DOP853", rtol=rtol, atol=atol,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    density = solution.y[:initial.size].T.reshape((-1, *initial.shape))
    return density, solution.y[initial.size:].T.real
