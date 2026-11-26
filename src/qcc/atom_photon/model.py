"""Closed Jaynes–Cummings model in the cavity rotating frame."""

import operator

import numpy as np

from qcc.core import basis, destroy


class JaynesCummings:
    """Atom-first tensor basis with atomic indices g=0 and e=1.

    levels counts the retained Fock states, starting at the vacuum.
    coupling and detuning are real angular frequencies in a common unit.
    All Hamiltonian entries have hbar divided out.
    """

    def __init__(self, levels, coupling, detuning):
        self.levels = operator.index(levels)
        self.coupling, self.detuning = float(coupling), float(detuning)
        if not np.all(np.isfinite([self.coupling, self.detuning])):
            raise ValueError("coupling and detuning must be finite")

        cavity_lowering = destroy(self.levels)
        atom_lowering = np.array([[0, 1], [0, 0]], dtype=float)
        atom_excited = atom_lowering.T @ atom_lowering
        self.atom_population = np.kron(atom_excited, np.eye(self.levels))
        self.photon_number = np.kron(np.eye(2), cavity_lowering.T @ cavity_lowering)
        self.excitation = self.atom_population + self.photon_number
        self.atom_lowering = np.kron(atom_lowering, np.eye(self.levels))
        self.cavity_lowering = np.kron(np.eye(2), cavity_lowering)
        exchange = np.kron(atom_lowering, cavity_lowering.T)
        self.hamiltonian = (
            self.detuning * self.atom_population + self.coupling * (exchange + exchange.T)
        )

    def ket(self, excited, photons):
        """Return |e,n> if excited is true and |g,n> otherwise."""
        return np.kron(basis(2, excited), basis(self.levels, photons))


def analytic_transfer(times, coupling, detuning, photons=0):
    """Evaluate the ideal |e,n> -> |g,n+1> transfer probability.

    The formula describes a complete excitation doublet of the untruncated
    model. An explicit pair requires at least n+2 Fock levels.
    """
    photons = operator.index(photons)
    if photons < 0:
        raise ValueError("photon occupation must be nonnegative")
    times = np.asarray(times, dtype=float)
    exchange_rate = 2 * coupling * np.sqrt(photons + 1)
    rabi_angular_frequency = np.hypot(detuning, exchange_rate)
    if rabi_angular_frequency == 0:
        return np.zeros_like(times)
    amplitude = (exchange_rate / rabi_angular_frequency) ** 2
    return amplitude * np.sin(0.5 * rabi_angular_frequency * times) ** 2
