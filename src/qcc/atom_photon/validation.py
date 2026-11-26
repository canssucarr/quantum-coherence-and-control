"""Measure errors against exact Jaynes–Cummings predictions and independent solvers."""

import argparse
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from qcc.atom_photon.model import JaynesCummings, analytic_transfer
from qcc.core import evolve_ivp, evolve_spectral, expectation, pure_density


def sector_metrics():
    """Test the 2D blocks across both signs of detuning and three Fock states."""
    coupling = 0.83
    times = np.linspace(0.0, 8.0, 4001)
    cases = []
    for photons in (0, 1, 2):
        for detuning in (-1.4, 0.0, 1.4):
            model = JaynesCummings(5, coupling, detuning)
            initial = model.ket(True, photons)
            final = model.ket(False, photons + 1)
            states = evolve_spectral(model.hamiltonian, initial, times)
            transfer = np.abs(states @ final.conj()) ** 2
            exact = analytic_transfer(times, coupling, detuning, photons)
            omega = float(np.hypot(detuning, 2 * coupling * np.sqrt(photons + 1)))
            peak_index = find_peaks(transfer)[0][0]

            def negative_transfer(time):
                state = evolve_spectral(model.hamiltonian, initial, [0.0, time])[-1]
                return -float(np.abs(np.vdot(final, state)) ** 2)

            peak = minimize_scalar(
                negative_transfer,
                bounds=(times[peak_index - 1], times[peak_index + 1]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            if not peak.success:
                raise RuntimeError(f"Could not refine transfer peak: {peak.message}")
            observed_omega = np.pi / peak.x
            basis = np.column_stack((initial, final))
            energies = np.linalg.eigvalsh(basis.conj().T @ model.hamiltonian @ basis)
            exact_energies = 0.5 * (detuning + np.array([-omega, omega]))
            cases.append({
                "initial_photons": photons,
                "coupling": coupling,
                "detuning": detuning,
                "exact_rabi_angular_frequency": omega,
                "numerical_rabi_angular_frequency": float(observed_omega),
                "rabi_angular_frequency_abs_error": float(abs(observed_omega - omega)),
                "peak_transfer_abs_error": float(abs(-peak.fun - (1 - (detuning / omega)**2))),
                "transfer_abs_error_max": float(np.max(np.abs(transfer - exact))),
                "dressed_energy_abs_error_max": float(np.max(np.abs(energies - exact_energies))),
            })
    return cases


def limiting_case_metrics():
    times = np.linspace(0.0, 8.0, 101)
    resonant = JaynesCummings(4, 0.83, 0.0)
    vacuum = resonant.ket(False, 0)
    vacuum_states = evolve_spectral(resonant.hamiltonian, vacuum, times)
    no_coupling = JaynesCummings(4, 0.0, 1.4)
    initial = no_coupling.ket(True, 1)
    uncoupled_states = evolve_spectral(no_coupling.hamiltonian, initial, times)
    expected_states = np.exp(-1j * no_coupling.detuning * times[:, None]) * initial
    return {
        "vacuum_state_abs_error_max": float(np.max(np.abs(vacuum_states - vacuum))),
        "zero_coupling_state_abs_error_max": float(np.max(np.abs(uncoupled_states - expected_states))),
        "zero_coupling_analytic_transfer_abs_max": float(np.max(analytic_transfer(times, 0.0, 1.4))),
        "zero_hamiltonian_analytic_transfer_abs_max": float(np.max(analytic_transfer(times, 0.0, 0.0))),
    }


def fock_cutoff_metrics():
    times = np.linspace(0.0, 8.0, 301)
    comparisons = []
    for photons in (0, 2):
        required_levels = photons + 2
        cutoffs = (required_levels - 1, required_levels, required_levels + 3)
        populations = []
        for levels in cutoffs:
            model = JaynesCummings(levels, 0.83, 0.0)
            states = evolve_spectral(model.hamiltonian, model.ket(True, photons), times)
            populations.append(expectation(states, model.atom_population))
        clipped, resolved, enlarged = populations
        comparisons.append({
            "initial_photons": photons,
            "fock_levels": list(cutoffs),
            "resolved_vs_enlarged_population_abs_error_max": float(np.max(np.abs(resolved - enlarged))),
            "clipped_vs_resolved_population_abs_error_max": float(np.max(np.abs(clipped - resolved))),
        })
    return comparisons


def solver_metrics():
    from qutip import basis, destroy, qeye, sesolve, tensor

    model = JaynesCummings(5, 0.83, 1.4)
    times = np.linspace(0.0, 20.0, 401)
    initial = (model.ket(False, 0) + 1j * model.ket(True, 0) - model.ket(False, 2)) / np.sqrt(3)
    spectral = evolve_spectral(model.hamiltonian, initial, times)
    density = pure_density(spectral)
    commutator = model.hamiltonian @ model.excitation - model.excitation @ model.hamiltonian
    invariants = {
        "hamiltonian_hermiticity_abs_error_max": float(np.max(np.abs(model.hamiltonian - model.hamiltonian.conj().T))),
        "excitation_commutator_abs_max": float(np.max(np.abs(commutator))),
        "state_norm_abs_error_max": float(np.max(np.abs(np.linalg.norm(spectral, axis=1) - 1))),
        "density_trace_abs_error_max": float(np.max(np.abs(np.trace(density, axis1=1, axis2=2) - 1))),
        "density_hermiticity_abs_error_max": float(np.max(np.abs(density - density.conj().swapaxes(1, 2)))),
        "density_min_eigenvalue": float(np.min(np.linalg.eigvalsh(density))),
        "excitation_expectation_abs_error_max": float(np.max(np.abs(expectation(spectral, model.excitation) - 1))),
        "energy_expectation_abs_error_max": float(np.max(np.abs(
            expectation(spectral, model.hamiltonian) - model.detuning / 3
        ))),
    }
    ivp = []
    for rtol, atol in ((1e-6, 1e-8), (1e-9, 1e-11), (1e-11, 1e-13)):
        states = evolve_ivp(model.hamiltonian, initial, times, rtol=rtol, atol=atol)
        ivp.append({
            "rtol": rtol,
            "atol": atol,
            "state_abs_error_max_vs_spectral": float(np.max(np.abs(states - spectral))),
            "atom_population_abs_error_max_vs_spectral": float(np.max(np.abs(
                expectation(states, model.atom_population) - expectation(spectral, model.atom_population)
            ))),
            "state_norm_abs_error_max": float(np.max(np.abs(np.linalg.norm(states, axis=1) - 1))),
        })

    # Assemble the Hamiltonian and initial state from QuTiP primitives independently.
    ground = basis(2, 0)
    excited = basis(2, 1)
    lowering = ground * excited.dag()
    a = destroy(model.levels)
    atom_population = tensor(excited.proj(), qeye(model.levels))
    hamiltonian = model.detuning * atom_population + model.coupling * (
        tensor(lowering, a.dag()) + tensor(lowering.dag(), a)
    )
    fock_zero = basis(model.levels, 0)
    fock_two = basis(model.levels, 2)
    initial_qutip = (tensor(ground, fock_zero) + 1j * tensor(excited, fock_zero) - tensor(ground, fock_two)).unit()
    options = {
        "method": "adams", "rtol": 1e-11, "atol": 1e-13,
        "normalize_output": False, "store_states": True,
    }
    result = sesolve(hamiltonian, initial_qutip, times, e_ops=[atom_population], options=options)
    states = np.vstack([state.full().ravel() for state in result.states])
    qutip = {
        "options": options,
        "hamiltonian_abs_error_max": float(np.max(np.abs(hamiltonian.full() - model.hamiltonian))),
        "state_abs_error_max_vs_spectral": float(np.max(np.abs(states - spectral))),
        "atom_population_abs_error_max_vs_spectral": float(np.max(np.abs(
            result.expect[0] - expectation(spectral, model.atom_population)
        ))),
        "state_norm_abs_error_max": float(np.max(np.abs(np.linalg.norm(states, axis=1) - 1))),
    }
    return invariants, ivp, qutip


def validation_report():
    """Return diagnostics and pass criteria as JSON-compatible values."""
    sectors = sector_metrics()
    limits = limiting_case_metrics()
    cutoffs = fock_cutoff_metrics()
    invariants, ivp, qutip = solver_metrics()
    thresholds = {
        "closed_system_abs_error_max": 5e-13,
        "rabi_angular_frequency_abs_error_max": 1e-6,
        "tight_solver_abs_error_max": 5e-9,
        "clipped_vs_resolved_population_abs_error_min": 0.99,
    }
    closed_limit = thresholds["closed_system_abs_error_max"]
    tight_limit = thresholds["tight_solver_abs_error_max"]
    checks = {
        "analytic_transfer": all(case["transfer_abs_error_max"] <= closed_limit for case in sectors),
        "peak_transfer": all(case["peak_transfer_abs_error"] <= closed_limit for case in sectors),
        "rabi_angular_frequency": all(
            case["rabi_angular_frequency_abs_error"] <= thresholds["rabi_angular_frequency_abs_error_max"]
            for case in sectors
        ),
        "dressed_energies": all(case["dressed_energy_abs_error_max"] <= closed_limit for case in sectors),
        "limiting_cases": max(limits.values()) <= closed_limit,
        "converged_cutoff": all(case["resolved_vs_enlarged_population_abs_error_max"] <= closed_limit for case in cutoffs),
        "clipped_sector_detected": all(
            case["clipped_vs_resolved_population_abs_error_max"] >= thresholds["clipped_vs_resolved_population_abs_error_min"]
            for case in cutoffs
        ),
        "spectral_invariants": max(abs(error) for error in invariants.values()) <= closed_limit,
        "tight_ivp": max(
            ivp[-1]["state_abs_error_max_vs_spectral"],
            ivp[-1]["atom_population_abs_error_max_vs_spectral"],
            ivp[-1]["state_norm_abs_error_max"],
        ) <= tight_limit,
        "ivp_tolerance_refinement": all(
            finer["state_abs_error_max_vs_spectral"] < coarser["state_abs_error_max_vs_spectral"]
            for coarser, finer in zip(ivp[:-1], ivp[1:])
        ),
        "qutip": qutip["hamiltonian_abs_error_max"] <= closed_limit and max(
            qutip["state_abs_error_max_vs_spectral"],
            qutip["atom_population_abs_error_max_vs_spectral"],
            qutip["state_norm_abs_error_max"],
        ) <= tight_limit,
    }
    return {
        "versions": {package: version(package) for package in ("numpy", "scipy", "qutip")},
        "thresholds": thresholds,
        "excitation_sectors": sectors,
        "limiting_cases": limits,
        "fock_cutoff": cutoffs,
        "spectral_invariants": invariants,
        "scipy_tolerance_sweep": ivp,
        "qutip_cross_check": qutip,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/validation.json"))
    args = parser.parse_args()
    if find_spec("qutip") is None:
        parser.error('QuTiP is required for the solver cross-check. Install with pip install -e ".[validation]".')
    report = validation_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    passed = sum(report["checks"].values())
    print(f"Passed {passed}/{len(report['checks'])} validation checks. Wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
