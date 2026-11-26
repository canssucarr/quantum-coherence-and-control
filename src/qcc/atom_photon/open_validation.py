"""Numerical cross-checks for excitation transfer with two loss channels."""

import argparse
import json
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from qcc.core import evolve_lindblad, evolve_spectral, pure_density

from .model import JaynesCummings
from .open_model import (
    asymptotic_cavity_yield,
    collapse_operators,
    sector_amplitudes,
    sector_yields,
)


TIGHT = {"rtol": 1e-11, "atol": 1e-13}
QUTIP_OPTIONS = {
    "method": "adams",
    "rtol": 1e-12,
    "atol": 1e-14,
    "normalize_output": False,
    "store_states": True,
}
THRESHOLDS = {
    "dynamics_abs_error": 5e-9,
    "physicality_abs_error": 5e-11,
    "asymptotic_abs_error": 5e-9,
}


def max_abs(values):
    """Maximum absolute element in the supplied trajectory or difference."""
    return float(np.max(np.abs(values)))


def propagate(model, initial, times, kappa, gamma, **options):
    """Integrate density and both jump fluxes using the shared solver."""
    collapses = collapse_operators(model, kappa, gamma)
    rates = [operator.conj().T @ operator for operator in collapses]
    return evolve_lindblad(
        model.hamiltonian, initial, times, collapses, fluxes=rates, **options,
    )


def qutip_trajectory(levels, coupling, detuning, kappa, gamma, times, *, coherent):
    """Build the operators, initial density and trajectory independently in QuTiP."""
    from qutip import basis, destroy, mesolve, qeye, tensor

    ground, excited = basis(2, 0), basis(2, 1)
    lower = tensor(ground * excited.dag(), qeye(levels))
    annihilate = tensor(qeye(2), destroy(levels))
    number_atom = lower.dag() * lower
    exchange = lower.dag() * annihilate
    hamiltonian = detuning * number_atom + coupling * (exchange + exchange.dag())
    ket = tensor(excited, basis(levels, 0))
    if coherent:
        ket = (tensor(ground, basis(levels, 0)) + 1j * ket).unit()
    result = mesolve(
        hamiltonian, ket.proj(), times,
        c_ops=[np.sqrt(kappa) * annihilate, np.sqrt(gamma) * lower],
        options=QUTIP_OPTIONS,
    )
    return np.stack([state.full() for state in result.states])


def reduced_density(model, times, kappa, gamma, *, coherent=False):
    """Embed the reduced amplitude solution and its loss in the tensor basis."""
    ground = model.ket(False, 0)
    excitation_basis = np.stack((model.ket(True, 0), model.ket(False, 1)))
    amplitudes = sector_amplitudes(times, model.coupling, model.detuning, kappa, gamma)
    survival = np.sum(np.abs(amplitudes) ** 2, axis=1)
    active_ket = amplitudes @ excitation_basis
    ground_weight = 1 - survival
    if coherent:
        active_ket = (ground + 1j * active_ket) / np.sqrt(2)
        ground_weight /= 2
    return pure_density(active_ket) + ground_weight[:, None, None] * pure_density(ground)


def comparison_metrics(*, include_qutip=True):
    """Test full matrices and channel fluxes, optionally also using QuTiP."""
    times = np.linspace(0, 10, 201)
    cases = []
    for coupling, detuning, kappa, gamma, coherent in (
        (0.9, 1.2, 0.8, 0.23, False),
        (0.7, -1.4, 0.4, 1.5, True),
        (0.5, 0.0, 2.25, 0.25, False),
    ):
        model = JaynesCummings(2, coupling, detuning)
        ground, excited = model.ket(False, 0), model.ket(True, 0)
        initial = (ground + 1j * excited) / np.sqrt(2) if coherent else excited
        states, yields = propagate(model, pure_density(initial), times, kappa, gamma, **TIGHT)
        qutip_error = {}
        if include_qutip:
            qutip = qutip_trajectory(
                model.levels, coupling, detuning, kappa, gamma, times, coherent=coherent,
            )
            qutip_error["vs_qutip_max_abs"] = max_abs(states - qutip)
        reduced = reduced_density(model, times, kappa, gamma, coherent=coherent)
        checkpoints = np.array([0, 13, 78, 141, 200])
        reduced_yields = np.array([
            sector_yields(times[index], coupling, detuning, kappa, gamma)
            for index in checkpoints
        ])
        initial_excitation = 0.5 if coherent else 1.0
        # Photon leakage and atom decay both remove exactly one excitation.
        remaining = np.einsum("tij,ji->t", states, model.excitation)
        ground_growth = (states[:, 0, 0] - states[0, 0, 0]).real
        cases.append({
            "parameters": {
                "g": coupling, "detuning": detuning, "kappa": kappa, "gamma": gamma,
                "vacuum_excited_superposition": coherent,
            },
            "density_errors": {
                **qutip_error,
                "vs_reduced_max_abs": max_abs(states - reduced),
                "trace_max_abs": max_abs(np.trace(states, axis1=1, axis2=2) - 1),
                "hermiticity_max_abs": max_abs(states - states.conj().swapaxes(1, 2)),
                "minimum_eigenvalue": float(np.min(np.linalg.eigvalsh(states))),
            },
            "flux_errors": {
                "reduced_yields_max_abs": max_abs(
                    yields[checkpoints] - initial_excitation * reduced_yields
                ),
                "channel_balance_max_abs": max_abs(
                    remaining + np.sum(yields, axis=1) - initial_excitation
                ),
                "ground_growth_vs_flux_max_abs": max_abs(ground_growth - np.sum(yields, axis=1)),
                "minimum_yield_increment": float(np.min(np.diff(yields, axis=0))),
            },
        })
    return cases


def limit_metrics():
    """Use closed evolution, independent exponential limits and the critical pole."""
    times = np.linspace(0, 8, 161)
    g, detuning, rate = 0.8, -1.1, 0.6
    model = JaynesCummings(2, g, detuning)
    ground, excited = model.ket(False, 0), model.ket(True, 0)
    coherent = (ground + 1j * excited) / np.sqrt(2)
    closed_kets = evolve_spectral(model.hamiltonian, coherent, times)
    no_loss, no_loss_yields = propagate(model, pure_density(coherent), times, 0, 0, **TIGHT)

    uncoupled = JaynesCummings(2, 0, detuning)
    photon = model.ket(False, 1)
    atomic, atomic_yields = propagate(uncoupled, pure_density(excited), times, 2 * rate, rate, **TIGHT)
    cavity, cavity_yields = propagate(uncoupled, pure_density(photon), times, rate, 2 * rate, **TIGHT)
    decay = np.exp(-rate * times)
    ground_density = pure_density(ground)
    equal, _ = propagate(model, pure_density(excited), times, rate, rate, **TIGHT)
    closed_excitation = pure_density(evolve_spectral(model.hamiltonian, excited, times))
    equal_expected = decay[:, None, None] * closed_excitation + (1 - decay[:, None, None]) * ground_density

    critical = JaynesCummings(2, g, 0)
    critical_kappa, critical_gamma = 4 * g + rate, rate
    critical_states, _ = propagate(
        critical, pure_density(excited), times, critical_kappa, critical_gamma, **TIGHT,
    )
    exact_critical_photon = g**2 * times**2 * np.exp(-(critical_kappa + critical_gamma) * times / 2)
    return {
        "zero_loss_density_max_abs": max_abs(no_loss - pure_density(closed_kets)),
        "zero_loss_yields_max_abs": max_abs(no_loss_yields),
        "zero_coupling_atomic_density_max_abs": max_abs(
            atomic - (decay[:, None, None] * pure_density(excited)
                      + (1 - decay[:, None, None]) * ground_density)
        ),
        "zero_coupling_cavity_density_max_abs": max_abs(
            cavity - (decay[:, None, None] * pure_density(photon)
                      + (1 - decay[:, None, None]) * ground_density)
        ),
        "zero_coupling_yields_max_abs": max(
            max_abs(atomic_yields - np.column_stack((np.zeros_like(decay), 1 - decay))),
            max_abs(cavity_yields - np.column_stack((1 - decay, np.zeros_like(decay)))),
        ),
        "equal_rates_density_max_abs": max_abs(equal - equal_expected),
        "critical_photon_population_max_abs": max_abs(critical_states[:, 1, 1] - exact_critical_photon),
    }


def cutoff_metrics():
    """Compare a complete excitation doublet with an enlarged Fock basis."""
    times = np.linspace(0, 8, 161)
    populations, channels = [], []
    for levels in (2, 5):
        model = JaynesCummings(levels, 0.7, 0.8)
        states, yields = propagate(
            model, pure_density(model.ket(True, 0)), times, 0.55, 0.3, **TIGHT,
        )
        populations.append(np.stack([
            np.einsum("tij,ji->t", states, observable)
            for observable in (model.atom_population, model.photon_number)
        ]))
        channels.append(yields)
    return {
        "fock_levels": [2, 5],
        "populations_max_abs": max_abs(populations[1] - populations[0]),
        "channel_yields_max_abs": max_abs(channels[1] - channels[0]),
    }


def tolerance_metrics():
    """Measure raw density and flux errors as the solver tolerances tighten."""
    times = np.linspace(0, 10, 201)
    model = JaynesCummings(2, 1.0, 0.65)
    kappa, gamma = 0.31, 0.11
    exact = reduced_density(model, times, kappa, gamma)
    final_yields = sector_yields(times[-1], model.coupling, model.detuning, kappa, gamma)
    initial = pure_density(model.ket(True, 0))
    sweep = []
    for rtol, atol in ((1e-6, 1e-8), (1e-9, 1e-11), (TIGHT["rtol"], TIGHT["atol"])):
        states, yields = propagate(model, initial, times, kappa, gamma, rtol=rtol, atol=atol)
        sweep.append({
            "rtol": rtol,
            "atol": atol,
            "density_max_abs": max_abs(states - exact),
            "final_yields_max_abs": max_abs(yields[-1] - final_yields),
        })
    return sweep


def asymptotic_metrics():
    """Compare the infinite-time branch formula with a long ODE integration."""
    # Time 120 is long enough for all these cases; the residual is checked explicitly.
    stop = 120.0
    cases = []
    for g, detuning, kappa, gamma in ((1.0, 0.9, 0.7, 0.6), (1.0, 0.0, 0.0, 0.65),
                                    (1.0, 0.0, 0.65, 0.0)):
        model = JaynesCummings(2, g, detuning)
        states, yields = propagate(
            model, pure_density(model.ket(True, 0)), [0.0, stop], kappa, gamma, **TIGHT,
        )
        # Integrate the reduced coherence equation to get the net transfer rate R.
        s = 0.5 * (kappa + gamma)
        transfer_rate = 2 * g**2 * s / (s**2 + detuning**2)
        exact = 1 / (1 + gamma / kappa + gamma / transfer_rate) if kappa else 0.0
        reduced = asymptotic_cavity_yield(g, detuning, kappa, gamma)
        cases.append({
            "parameters": {"g": g, "detuning": detuning, "kappa": kappa, "gamma": gamma},
            "stop": stop,
            "analytical_cavity_yield": exact,
            "integrated_cavity_yield": float(yields[-1, 0]),
            "remaining_excitation_abs": float(abs(np.trace(states[-1] @ model.excitation))),
            "integrated_channels_max_abs_error": max_abs(yields[-1] - [exact, 1 - exact]),
            "reduced_cavity_yield_abs_error": float(abs(reduced - exact)),
        })
    return cases


def validation_report():
    """Record software versions, estimates, tolerances and pass flags."""
    comparisons = comparison_metrics()
    limits = limit_metrics()
    cutoff = cutoff_metrics()
    tolerance = tolerance_metrics()
    asymptotic = asymptotic_metrics()
    dynamics_limit = THRESHOLDS["dynamics_abs_error"]
    physicality_limit = THRESHOLDS["physicality_abs_error"]
    branch_limit = THRESHOLDS["asymptotic_abs_error"]
    checks = {
        "qutip_agreement": all(c["density_errors"]["vs_qutip_max_abs"] <= dynamics_limit for c in comparisons),
        "reduced_density_agreement": all(
            c["density_errors"]["vs_reduced_max_abs"] <= dynamics_limit for c in comparisons
        ),
        "density_physicality": all(
            c["density_errors"]["trace_max_abs"] <= physicality_limit
            and c["density_errors"]["hermiticity_max_abs"] <= physicality_limit
            and c["density_errors"]["minimum_eigenvalue"] >= -physicality_limit
            for c in comparisons
        ),
        "channel_conservation": all(
            c["flux_errors"]["channel_balance_max_abs"] <= physicality_limit
            and c["flux_errors"]["ground_growth_vs_flux_max_abs"] <= physicality_limit
            and c["flux_errors"]["minimum_yield_increment"] >= -physicality_limit
            for c in comparisons
        ),
        "finite_time_channel_yields": all(
            c["flux_errors"]["reduced_yields_max_abs"] <= dynamics_limit for c in comparisons
        ),
        "analytical_limits": max(limits.values()) <= dynamics_limit,
        "fock_cutoff": max(cutoff["populations_max_abs"], cutoff["channel_yields_max_abs"]) <= dynamics_limit,
        "tolerance_refinement": all(
            a["density_max_abs"] > b["density_max_abs"]
            for a, b in zip(tolerance[:-1], tolerance[1:])
        ) and tolerance[-1]["density_max_abs"] <= dynamics_limit,
        "asymptotic_channel_yields": all(
            max(c["remaining_excitation_abs"], c["integrated_channels_max_abs_error"],
                c["reduced_cavity_yield_abs_error"]) <= branch_limit
            for c in asymptotic
        ),
    }
    return {
        "versions": {name: version(name) for name in ("numpy", "scipy", "qutip")},
        "thresholds": THRESHOLDS,
        "scipy_tight_options": TIGHT,
        "qutip_options": QUTIP_OPTIONS,
        "cases": comparisons,
        "limits": limits,
        "fock_cutoff": cutoff,
        "tolerance_sweep": tolerance,
        "asymptotic_channels": asymptotic,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/open_atom_photon/validation.json"))
    args = parser.parse_args()
    if find_spec("qutip") is None:
        parser.error('QuTiP is required for the solver cross-check. Install with pip install -e ".[validation]".')
    report = validation_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Passed {sum(report['checks'].values())}/{len(report['checks'])} open-system checks. Wrote {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
