"""Measure two-emitter errors against analytical solutions and QuTiP."""

import argparse
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .model import DARK, EE, EG, N, evolve_two, observable, populations

PARAMETERS = dict(collective=.9, correlation=.78, independent=.12,
                  mismatch=.32, imbalance=.24, dephasing=.08)


def max_abs(values):
    return float(np.max(np.abs(values)))


def qutip_errors():
    """Independently construct the channel diagonalization and evolve with Adams."""
    from qutip import basis, mesolve, qeye, tensor

    p = PARAMETERS
    g, e = basis(2, 0), basis(2, 1)
    s1 = tensor(g * e.dag(), qeye(2))
    s2 = tensor(qeye(2), g * e.dag())
    n1, n2 = s1.dag() * s1, s2.dag() * s2
    h = p["mismatch"] * (n1 - n2) / 2
    w = np.array([1 + p["imbalance"], 1 - p["imbalance"]])
    w *= np.sqrt(2) / np.linalg.norm(w)
    gamma = p["collective"] * np.outer(w, w) * np.array([
        [1, p["correlation"]], [p["correlation"], 1]
    ]) + p["independent"] * np.eye(2)
    rates, modes = np.linalg.eigh(gamma)
    jumps = [np.sqrt(rate) * (mode[0]*s1 + mode[1]*s2)
             for rate, mode in zip(rates, modes.T, strict=True)]
    jumps += [np.sqrt(p["dephasing"]/2) * (qeye([2, 2]) - 2*n) for n in (n1, n2)]
    dark = (tensor(e, g) - tensor(g, e)).unit()
    initial = (tensor(e, e) + 1j*dark).unit()
    times = np.linspace(0, 12, 241)
    scipy, counts = evolve_two(times, (EE + 1j*DARK)/np.sqrt(2), **p, rtol=1e-11, atol=1e-13)
    qutip = mesolve(h, initial.proj(), times, jumps, options={
        "method": "adams", "rtol": 1e-11, "atol": 1e-13,
        "normalize_output": False, "store_states": True,
    })
    return {
        "density_vs_qutip": max_abs(scipy - np.array([x.full() for x in qutip.states])),
        "trace": max_abs(np.trace(scipy, axis1=1, axis2=2)-1),
        "hermiticity": max_abs(scipy - scipy.swapaxes(1, 2).conj()),
        "minimum_eigenvalue": float(np.linalg.eigvalsh(scipy).min()),
        "excitation_balance": max_abs(observable(scipy, N) + counts - 1.5),
    }


def run(output):
    times = np.linspace(0, 12, 241)
    rho, counts = evolve_two(times, EG, correlation=.65, independent=.08, rtol=1e-11, atol=1e-13)
    bright = .5*np.exp(-1.73*times)
    dark = .5*np.exp(-.43*times)
    exact = np.column_stack((bright, dark, 1-bright-dark))
    errors = qutip_errors()
    errors["analytical_populations"] = max_abs(populations(rho)-exact)
    errors["analytical_counts"] = max_abs(counts-exact[:, 2])
    tolerances = ((1e-6, 1e-8), (1e-9, 1e-11), (1e-11, 1e-13), (1e-13, 1e-15))
    trajectories = [evolve_two(times, (EE+1j*DARK)/np.sqrt(2), **PARAMETERS, rtol=r, atol=a)[0]
                    for r, a in tolerances]
    refinement = [{"rtol": r, "atol": a, "max_error_vs_reference": max_abs(x-trajectories[-1])}
                  for (r, a), x in zip(tolerances[:-1], trajectories[:-1], strict=True)]
    thresholds = {"density_error": 2e-9, "invariance_and_positivity": 2e-11}
    checks = {
        "density_comparison": all(errors[key] < thresholds["density_error"]
                                  for key in ("density_vs_qutip", "analytical_populations", "analytical_counts")),
        "invariants": all(abs(errors[key]) < thresholds["invariance_and_positivity"]
                          for key in ("trace", "hermiticity", "excitation_balance", "minimum_eigenvalue")),
        "refinement": all(a["max_error_vs_reference"] > b["max_error_vs_reference"]
                          for a, b in zip(refinement[:-1], refinement[1:], strict=True)),
    }
    data = {"versions": {name: version(name) for name in ("numpy", "scipy", "qutip")},
            "combined_channel_parameters": PARAMETERS, "errors": errors, "thresholds": thresholds,
            "refinement": refinement, "reference_tolerance": tolerances[-1], "checks": checks}
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Passed {sum(checks.values())}/{len(checks)} collective validation groups.")
    return all(checks.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/collective"))
    args = parser.parse_args()
    if find_spec("qutip") is None:
        parser.exit(2, "Module B full validation requires QuTiP. Install requirements-lock.txt.\n")
    return 0 if run(args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
