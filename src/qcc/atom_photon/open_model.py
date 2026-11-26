"""Undriven atom–cavity model with separate Markovian loss channels."""

import numpy as np
from scipy.linalg import expm


def _decay_rates(kappa, gamma):
    kappa, gamma = float(kappa), float(gamma)
    if not np.all(np.isfinite([kappa, gamma])) or min(kappa, gamma) < 0:
        raise ValueError("decay rates must be finite and nonnegative")
    return kappa, gamma


def collapse_operators(model, kappa, gamma):
    """Return (cavity leakage, atomic emission) in the atom-first basis."""
    kappa, gamma = _decay_rates(kappa, gamma)
    return np.sqrt(kappa) * model.cavity_lowering, np.sqrt(gamma) * model.atom_lowering


def sector_amplitudes(times, coupling, detuning, kappa, gamma):
    """Return unnormalized no-jump amplitudes of |e,0> and |g,1>.

    Initial state is |e,0>. Every loss leaves the joint vacuum, so the
    squared moduli also give the unconditional populations of these states.
    """
    kappa, gamma = _decay_rates(kappa, gamma)
    times = np.asarray(times, dtype=float)
    if not np.all(np.isfinite(times)) or np.any(times < 0):
        raise ValueError("times must be finite and nonnegative")
    if not np.all(np.isfinite([coupling, detuning])):
        raise ValueError("coupling and detuning must be finite")
    center = -(kappa + gamma) / 4 - 0.5j * detuning
    difference = (kappa - gamma) / 4 - 0.5j * detuning
    splitting = np.sqrt(difference**2 - coupling**2 + 0j)
    upper = np.exp((center + splitting) * times)
    lower = np.exp((center - splitting) * times)
    # expm1 handles near-coincident poles without dividing a rounded difference.
    if splitting == 0:
        divided_difference = times * upper
    else:
        divided_difference = upper * (-np.expm1(-2 * splitting * times)) / (2 * splitting)
    return np.stack((
        0.5 * (upper + lower) + difference * divided_difference,
        -1j * coupling * divided_difference,
    ), axis=-1)


def sector_yields(time, coupling, detuning, kappa, gamma):
    """Return integrated cavity and atomic emission probabilities from |e,0>."""
    kappa, gamma = _decay_rates(kappa, gamma)
    if not np.all(np.isfinite([time, coupling, detuning])) or time < 0:
        raise ValueError("time must be finite and nonnegative and frequencies finite")
    coherence_decay = (kappa + gamma) / 2
    g = coupling
    # Variables are Pe, Pc, Re(rho_ec), Im(rho_ec), I_cavity, I_atom.
    generator = np.array([
        [-gamma, 0, 0, -2*g, 0, 0],
        [0, -kappa, 0, 2*g, 0, 0],
        [0, 0, -coherence_decay, detuning, 0, 0],
        [g, -g, -detuning, -coherence_decay, 0, 0],
        [0, kappa, 0, 0, 0, 0],
        [gamma, 0, 0, 0, 0, 0],
    ])
    return expm(time * generator)[-2:, 0]


def asymptotic_cavity_yield(coupling, detuning, kappa, gamma):
    """Infinite-window cavity-channel probability for initial |e,0>."""
    kappa, gamma = _decay_rates(kappa, gamma)
    if not np.all(np.isfinite([coupling, detuning])):
        raise ValueError("coupling and detuning must be finite")
    if kappa == 0 or coupling == 0:
        return 0.0
    if gamma == 0:
        return 1.0
    coherence_decay = (kappa + gamma) / 2
    exchange = 2 * coupling**2 * coherence_decay / (coherence_decay**2 + detuning**2)
    return kappa * exchange / (gamma * kappa + (gamma + kappa) * exchange)
