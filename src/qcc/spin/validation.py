"""Validate driven spin density dynamics independently against QuTiP."""

import argparse
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from qcc.core import evolve_lindblad, pure_density

from .model import spin_collapses, spin_hamiltonian


def metrics():
    from qutip import basis, mesolve, sigmax, sigmay, sigmaz

    delta, omega, phase = .72, 1.4, .63
    t1, tphi = 9., 5.
    times = np.linspace(0, 16, 321)
    h = spin_hamiltonian(delta, omega, phase)
    jumps = spin_collapses(t1, tphi)
    ket = np.array([np.sqrt(.3), np.sqrt(.7)*1j])
    initial = pure_density(ket)
    qg, qe = basis(2, 0), basis(2, 1)
    qh = (delta*sigmaz() + omega*(np.cos(phase)*sigmax() + np.sin(phase)*sigmay()))/2
    qj = (qg*qe.dag() / np.sqrt(t1), sigmaz() / np.sqrt(2*tphi))
    result = mesolve(qh, (ket[0]*qg+ket[1]*qe).proj(), times, qj, options={
        "rtol": 1e-12, "atol": 1e-14, "method": "adams", "normalize_output": False,
        "store_states": True,
    })
    reference, _ = evolve_lindblad(h, initial, times, jumps, rtol=1e-13, atol=1e-15)
    cases = []
    for rtol, atol in [(1e-6, 1e-8), (1e-9, 1e-11), (1e-11, 1e-13)]:
        rho, _ = evolve_lindblad(h, initial, times, jumps, rtol=rtol, atol=atol)
        cases.append({"rtol": rtol, "atol": atol,
                      "max_error": float(np.max(np.abs(rho-reference)))})
    qutip = np.stack([state.full() for state in result.states])
    return {
        "versions": {name: version(name) for name in ("numpy", "scipy", "qutip")},
        "drive_parameters": {"detuning": delta, "drive": omega, "phase": phase,
                             "t1_ms": t1, "tphi_ms": tphi},
        "maximum_element_error_vs_qutip": float(np.max(np.abs(rho-qutip))),
        "maximum_trace_error": float(np.max(np.abs(np.trace(rho, axis1=1, axis2=2)-1))),
        "maximum_hermiticity_error": float(np.max(np.abs(rho-rho.swapaxes(1, 2).conj()))),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(rho).min()),
        "solver_refinement": cases,
        "tighter_reference": {"rtol": 1e-13, "atol": 1e-15},
        "limits": {"maximum_element_error_vs_qutip": 2e-9, "invariants": 2e-11},
    }


def passes(result):
    errors = [case["max_error"] for case in result["solver_refinement"]]
    invariant = max(result["maximum_trace_error"], result["maximum_hermiticity_error"],
                    -result["minimum_eigenvalue"])
    return bool(
        result["maximum_element_error_vs_qutip"] < result["limits"]["maximum_element_error_vs_qutip"]
        and invariant < result["limits"]["invariants"]
        and errors[0] > errors[1] > errors[2]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    output = parser.parse_args().output
    if find_spec("qutip") is None:
        parser.exit(2, "Module C full validation requires QuTiP. Install requirements-lock.txt.\n")
    result = metrics()
    result["passed"] = passes(result)
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Spin density validation passed: {result['passed']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
