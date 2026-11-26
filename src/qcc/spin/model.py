"""Spin-1/2 operators, with time in ms and angular frequencies in rad/ms."""

import numpy as np

from qcc.core import basis

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
GROUND, EXCITED = basis(2, 0), basis(2, 1)
PROTON_GAMMA = 2 * np.pi * .042577478461


def spin_hamiltonian(detuning=0., drive=0., phase=0.):
    """Return H/hbar in the carrier frame, with detuning = carrier − Larmor."""
    return (detuning * Z + drive * (np.cos(phase) * X + np.sin(phase) * Y)) / 2


def rotation(angle, phase=0.):
    """Return the unitary rotation of the Bloch vector around a transverse axis."""
    axis = np.cos(phase) * X + np.sin(phase) * Y
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * axis


def spin_collapses(t1=np.inf, tphi=np.inf):
    """Return ground-directed relaxation and pure dephasing jump operators."""
    if not (t1 > 0 and tphi > 0):
        raise ValueError("T1 and pure-dephasing time must be positive")
    lowering = np.outer(GROUND, EXCITED.conj())
    return tuple(jump for jump in (lowering / np.sqrt(t1), Z / np.sqrt(2*tphi)) if np.any(jump))


def bloch(density):
    """Return the Pauli expectations in x, y, z order."""
    return np.einsum("...ij,kji->...k", density, np.stack((X, Y, Z))).real
