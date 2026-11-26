"""Finite-N collective emission with Dicke ladders and tensor benchmarks."""

import argparse
import csv
import json
from dataclasses import dataclass
from functools import reduce
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp

from qcc.core import evolve_lindblad, pure_density


CONFIGURATIONS = ("fully_inverted", "symmetric_partial", "localized_one")
MODES = ("collective", "independent")


@dataclass
class CountTrajectory:
    """Statistics in units of the isolated single-emitter decay rate."""

    populations: np.ndarray
    remaining: np.ndarray
    intensity: np.ndarray
    emitted: np.ndarray
    peak_tau: float
    peak_intensity: float


def ladder_rates(emitters, *, collective):
    """Get rates indexed by excitation count, with unit single-emitter rate."""
    excitations = np.arange(emitters + 1, dtype=float)
    return excitations * (emitters - excitations + 1) if collective else excitations


def _initial_count(emitters, configuration):
    return {
        "fully_inverted": emitters,
        "symmetric_partial": emitters // 2,
        "localized_one": 1,
    }[configuration]


def trajectory(emitters, configuration, mode, times, *, rtol=1e-12, atol=1e-14):
    """Propagate a preparation under independent or collective lowering.

    For collective symmetric states, the count probabilities are the
    populations of the symmetric ladder. Independent count probabilities
    also close, even when the many-body state leaves that subspace.
    For one localized collective excitation, use its exact bright weight.
    """
    if emitters < 2 or configuration not in CONFIGURATIONS or mode not in MODES:
        raise ValueError("need at least two emitters and a defined configuration and mode")
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1 or not times.size or not np.all(np.isfinite(times))
        or times[0] != 0 or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("times must be finite and increasing from zero")
    collective = mode == "collective"
    k_initial = _initial_count(emitters, configuration)
    counts = np.arange(emitters + 1)
    if configuration == "localized_one" and collective:
        exponential = np.exp(-emitters * times)
        emitted = -np.expm1(-emitters * times) / emitters
        populations = np.zeros((times.size, emitters + 1))
        populations[:, 0] = emitted
        populations[:, 1] = 1 - emitted
        return CountTrajectory(populations, populations[:, 1], exponential, emitted, 0.0, 1.0)

    rates = ladder_rates(emitters, collective=collective)
    generator = np.zeros((emitters + 2, emitters + 2))
    generator[counts, counts] = -rates
    generator[counts[:-1], counts[1:]] = rates[1:]
    generator[-1, :-1] = rates
    initial = np.zeros(emitters + 2)
    initial[k_initial] = 1
    intensity_row = np.r_[rates, 0.]

    if times.size == 1:
        return CountTrajectory(
            initial[None, :-1], np.array([float(k_initial)]),
            np.array([rates[k_initial]]), np.zeros(1), 0.0, float(rates[k_initial]),
        )

    intensity_derivative = intensity_row @ generator

    def maximum(_tau, state):
        return float(intensity_derivative @ state)

    maximum.direction = -1
    solution = solve_ivp(
        lambda _tau, state: generator @ state, (0, times[-1]), initial,
        method="DOP853", rtol=rtol, atol=atol, t_eval=times, events=maximum,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    populations = solution.y[:-1].T
    intensity = populations @ rates
    event_values = solution.y_events[0].reshape(-1, initial.size) @ intensity_row
    candidate_values = np.r_[intensity[0], event_values, intensity[-1]]
    candidate_times = np.r_[times[0], solution.t_events[0], times[-1]]
    best = int(np.argmax(candidate_values))
    return CountTrajectory(
        populations, populations @ counts, intensity, solution.y[-1],
        float(candidate_times[best]), float(candidate_values[best]),
    )


def _tensor_preparation(emitters, configuration):
    occupancy = np.array([index.bit_count() for index in range(2**emitters)])
    if configuration == "localized_one":
        initial = np.zeros(2**emitters)
        initial[2**(emitters - 1)] = 1
    else:
        initial = (occupancy == _initial_count(emitters, configuration)).astype(float)
        initial /= np.linalg.norm(initial)
    return occupancy, initial


def tensor_observables(emitters, configuration, mode, times):
    """Independently propagate the full tensor density matrix for small N."""
    if not 2 <= emitters <= 4:
        raise ValueError("full tensor validation uses two through four emitters")
    occupancy, initial = _tensor_preparation(emitters, configuration)
    lowering = np.array([[0., 1.], [0., 0.]])
    local = tuple(
        reduce(np.kron, [lowering if site == index else np.eye(2) for site in range(emitters)])
        for index in range(emitters)
    )
    channels = (sum(local),) if mode == "collective" else local
    flux_operator = sum(channel.T @ channel for channel in channels)
    density, emitted = evolve_lindblad(
        np.zeros_like(flux_operator), pure_density(initial), times, channels,
        fluxes=(flux_operator,), rtol=1e-11, atol=1e-13,
    )
    diagonal = np.diagonal(density, axis1=1, axis2=2).real
    populations = diagonal @ (occupancy[:, None] == np.arange(emitters + 1))
    intensity = np.einsum("tij,ji->t", density, flux_operator).real
    return populations, intensity, emitted[:, 0]


def tensor_validation():
    """Measure full-versus-reduced errors across three preparations."""
    errors = {"populations": 0.0, "intensity": 0.0, "integrated_emission": 0.0}
    times = np.linspace(0., 4., 121)
    for emitters in (2, 3, 4):
        for configuration in CONFIGURATIONS:
            for mode in MODES:
                reduced = trajectory(emitters, configuration, mode, times, rtol=1e-11, atol=1e-13)
                full = tensor_observables(emitters, configuration, mode, times)
                reference = (reduced.populations, reduced.intensity, reduced.emitted)
                for key, observed, expected in zip(errors, full, reference, strict=True):
                    errors[key] = max(errors[key], float(np.max(np.abs(observed - expected))))
    return errors


def _write_table(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _plot(output, times, sizes, trajectories):
    with mpl.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        figure = Figure(figsize=(10.1, 6.8), layout="constrained")
        full, peaks, delays, localized = figure.subplots(2, 2).ravel()
        for emitters, color in ((2, "#009E73"), (4, "#0072B2"), (8, "#D55E00")):
            for mode in MODES:
                result = trajectories[emitters, "fully_inverted", mode]
                full.plot(times, result.intensity, color=color, ls="-" if mode == "collective" else "--")
            full.plot([], [], color=color, label=f"N = {emitters}")
        comparison_handles = [
            Line2D([], [], ls="-", color="0.25", label="Collective"),
            Line2D([], [], ls="--", color="0.25", label="Independent"),
        ]
        full.legend(handles=full.get_legend_handles_labels()[0] + comparison_handles, frameon=False,
                    fontsize=8, ncols=2)
        full.set(xlim=(0, 2), xlabel=r"Time $\tau$", ylabel=r"Intensity $I/\Gamma_{\rm ref}$",
                 title="Emission from fully excited ensembles")
        for configuration, title, color in (
            ("fully_inverted", "Fully excited", "#0072B2"),
            ("symmetric_partial", "Symmetric partial", "#D55E00"),
        ):
            for mode in MODES:
                style = "-" if mode == "collective" else "--"
                values = [trajectories[n, configuration, mode].peak_intensity for n in sizes]
                peaks.plot(sizes, values, color=color, ls=style, marker="o", ms=4,
                           label=title if mode == "collective" else None)
        peaks.legend(handles=peaks.get_legend_handles_labels()[0] + comparison_handles,
                     frameon=False, fontsize=8)
        peaks.set(xlabel="Number of emitters N", ylabel=r"Peak intensity $I_*/\Gamma_{\rm ref}$",
                  title="Finite-size peak intensity", xticks=sizes)
        for mode, color, style, marker in (
            ("collective", "#0072B2", "-", "o"), ("independent", "#D55E00", "--", "s"),
        ):
            values = [trajectories[n, "fully_inverted", mode].peak_tau for n in sizes]
            delays.plot(sizes, values, color=color, ls=style, marker=marker, ms=4, label=mode.capitalize())
        delays.legend(frameon=False, fontsize=8)
        delays.set(xlabel="Number of emitters N", ylabel=r"Peak time $\tau_*$",
                   title="Time of peak after full inversion", xticks=sizes, ylim=(-0.015, None))
        for emitters, color in ((2, "#009E73"), (8, "#D55E00")):
            result = trajectories[emitters, "localized_one", "collective"]
            localized.plot(times, result.remaining, color=color, label=f"Collective, N = {emitters}")
        localized.plot(times, trajectories[8, "localized_one", "independent"].remaining,
                       color="0.2", ls="--", label="Independent, any N")
        localized.legend(frameon=False, fontsize=8)
        localized.set(xlim=(0, 4), ylim=(-0.025, 1.035), xlabel=r"Time $\tau$",
                      ylabel="Remaining excitation", title="Decay of one localized excitation")
        for axis in (full, peaks, delays, localized):
            axis.grid(alpha=0.2)
        for suffix in ("png", "pdf"):
            figure.savefig(output / "figures" / f"dicke_emission.{suffix}", dpi=300)


def run(output):
    """Write all finite-N trajectories, peak metrics, validation, and a figure."""
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    times = np.linspace(0., 8., 801)
    sizes = list(range(2, 9))
    records, rows, trajectories = [], [], {}
    peak_change, time_change = 0., 0.
    normalization_error, min_population = 0., 0.
    for emitters in sizes:
        for configuration in CONFIGURATIONS:
            for mode in MODES:
                result = trajectory(emitters, configuration, mode, times)
                refined = trajectory(emitters, configuration, mode, times, rtol=1e-13, atol=1e-15)
                peak_change = max(peak_change, abs(result.peak_intensity - refined.peak_intensity))
                time_change = max(time_change, abs(result.peak_tau - refined.peak_tau))
                trajectories[emitters, configuration, mode] = result
                k_initial = _initial_count(emitters, configuration)
                balance = np.max(np.abs(result.emitted + result.remaining - k_initial))
                normalization_error = max(
                    normalization_error, float(np.max(np.abs(result.populations.sum(axis=1) - 1))),
                )
                min_population = min(min_population, float(result.populations.min()))
                condition = {"emitters": emitters, "configuration": configuration, "channel": mode}
                records.append({
                    **condition, "initial_excitations": k_initial, "peak_tau": result.peak_tau,
                    "peak_intensity": result.peak_intensity, "emitted_by_tau_8": float(result.emitted[-1]),
                    "remaining_at_tau_8": float(result.remaining[-1]), "balance_max_error": float(balance),
                })
                for time, remaining, intensity, emitted in zip(
                    times, result.remaining, result.intensity, result.emitted, strict=True
                ):
                    rows.append({
                        **condition, "tau": time, "remaining": remaining,
                        "intensity_over_gamma_ref": intensity, "integrated_emission": emitted,
                    })
    _write_table(output / "data" / "dicke_trajectories.csv", rows)
    _write_table(output / "data" / "dicke_metrics.csv", records)
    _plot(output, times, sizes, trajectories)
    validation = tensor_validation()
    balance_error = max(record["balance_max_error"] for record in records)
    thresholds = {
        "tensor": 5e-9, "balance": 5e-11, "population": 5e-11, "peak_intensity": 5e-8, "peak_tau": 5e-8,
    }
    passed = (
        max(validation.values()) <= thresholds["tensor"]
        and balance_error <= thresholds["balance"]
        and max(normalization_error, abs(min_population)) <= thresholds["population"]
        and peak_change <= thresholds["peak_intensity"]
        and time_change <= thresholds["peak_tau"]
    )
    summary = {
        "sizes": sizes, "window_tau": [0., 8.], "tensor_benchmark_max_abs_errors": validation,
        "max_excitation_balance_abs_error": balance_error,
        "max_normalization_abs_error": normalization_error,
        "minimum_count_probability": min_population,
        "ode_tolerances": {"standard": [1e-12, 1e-14], "refined": [1e-13, 1e-15], "tensor": [1e-11, 1e-13]},
        "max_peak_intensity_change_tightening_tolerance": peak_change,
        "max_peak_tau_change_tightening_tolerance": time_change, "validation_thresholds": thresholds,
        "passed": bool(passed), "cases": records,
    }
    (output / "dicke_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/collective"))
    args = parser.parse_args()
    result = run(args.output)
    print(f"Dicke experiment written to {args.output}. Validation passed: {result['passed']}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
