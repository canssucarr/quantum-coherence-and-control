"""Run the intracavity transfer and photon extraction studies."""

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.optimize import brentq, minimize_scalar

from qcc.core import evolve_lindblad, pure_density

from .experiment import BLUE, ORANGE, STYLE, _grid, _save_csv, _save_figure
from .model import JaynesCummings, analytic_transfer
from .open_model import (
    asymptotic_cavity_yield,
    collapse_operators,
    sector_amplitudes,
    sector_yields,
)

THRESHOLDS = (0.5, 0.75, 0.9)
CONTOUR_STYLES = {0.5: "solid", 0.75: "dashed", 0.9: "dotted"}
PEAK_TIME_TOL = 1e-11
PEAK_TIE_TOL = 2e-12


def _transfer_extrema(duration, coupling, detuning, kappa, gamma, samples_per_period):
    """Return interior local maxima, bracketed by changes in population slope."""
    parameters = (coupling, detuning, kappa, gamma)

    def derivative(times):
        atom, cavity = np.moveaxis(sector_amplitudes(times, *parameters), -1, 0)
        cavity_dot = -1j * coupling * atom - 0.5 * kappa * cavity
        return 2 * (cavity.conj() * cavity_dot).real

    omega = np.hypot(detuning, 2 * coupling)
    periods = duration * omega / (2 * np.pi)
    intervals = max(4 * samples_per_period, int(np.ceil(periods * samples_per_period)))
    times = np.linspace(0.0, duration, intervals + 1)
    slope = derivative(times)
    brackets = np.flatnonzero((slope[:-1] >= 0) & (slope[1:] < 0))
    return [
        brentq(derivative, times[index], times[index + 1], xtol=PEAK_TIME_TOL)
        for index in brackets
    ]


def peak_transfer(duration, coupling, detuning, kappa, gamma, *, samples_per_period=64):
    """Return maximum photon probability and earliest tied time in [0, duration]."""
    if not np.isfinite(duration) or duration <= 0 or samples_per_period < 2:
        raise ValueError("a positive duration and at least two samples per period are required")
    if coupling == 0:
        return 0.0, 0.0
    extrema = _transfer_extrema(duration, coupling, detuning, kappa, gamma, samples_per_period)
    times = np.array([0.0, *extrema, duration])
    amplitudes = sector_amplitudes(times, coupling, detuning, kappa, gamma)
    photon = np.abs(amplitudes[:, 1]) ** 2
    largest = np.max(photon)
    # Ties are relative to the probability scale for this parameter set.
    earliest = np.flatnonzero(largest - photon <= PEAK_TIE_TOL * largest)[0]
    return float(photon[earliest]), float(times[earliest])


def _observables(densities, model):
    excited = np.einsum("tij,ji->t", densities, model.atom_population).real
    photon = np.einsum("tij,ji->t", densities, model.photon_number).real
    vacuum = model.ket(False, 0)
    ground = np.einsum("i,tij,j->t", vacuum.conj(), densities, vacuum).real
    return excited, photon, ground


def _dynamics(config, duration, samples, time_points, output):
    times = np.linspace(0.0, duration, time_points)
    cases = config["cases"]
    coupling = config["coupling"]
    figure = Figure(figsize=(11.8, 5.6), layout="constrained")
    axes = figure.subplots(2, len(cases), sharex=True, sharey=True, squeeze=False)
    rows = []
    records = []

    for column, case in enumerate(cases):
        delta, kappa, gamma = (case[key] for key in ("detuning", "kappa", "gamma"))
        model = JaynesCummings(2, coupling, delta)
        densities, integrated = evolve_lindblad(
            model.hamiltonian, pure_density(model.ket(True, 0)), times,
            collapse_operators(model, kappa, gamma),
            fluxes=(kappa * model.photon_number, gamma * model.atom_population),
        )
        excited, photon, ground = _observables(densities, model)
        extracted, atomic_loss = integrated.T
        remaining = excited + photon
        exact = np.abs(sector_amplitudes(times, coupling, delta, kappa, gamma)) ** 2
        closed = analytic_transfer(times, coupling, delta)
        peak, peak_time = peak_transfer(
            duration, coupling, delta, kappa, gamma, samples_per_period=samples,
        )
        ideal_peak, ideal_time = peak_transfer(
            duration, coupling, delta, 0.0, 0.0, samples_per_period=samples,
        )
        maxima = _transfer_extrema(duration, coupling, delta, kappa, gamma, samples)
        second_to_first = None
        if len(maxima) >= 2:
            peak_pops = np.abs(sector_amplitudes(maxima[:2], coupling, delta, kappa, gamma)[:, 1]) ** 2
            second_to_first = float(peak_pops[1] / peak_pops[0])
        balance_error = np.max(np.abs(remaining + extracted + atomic_loss - 1))
        records.append({
            **case, "peak_probability": peak, "peak_tau": peak_time,
            "closed_peak_probability": ideal_peak, "closed_peak_tau": ideal_time,
            "peak_probability_change": peak - ideal_peak, "peak_tau_change": peak_time - ideal_time,
            "second_to_first_local_peak_ratio": second_to_first,
            "cavity_yield_at_window": float(extracted[-1]),
            "atomic_yield_at_window": float(atomic_loss[-1]),
            "remaining_at_window": float(remaining[-1]),
            "cavity_yield_infinite_time": asymptotic_cavity_yield(coupling, delta, kappa, gamma),
            "density_vs_reduced_max_error": float(np.max(np.abs(np.column_stack((excited, photon)) - exact))),
            "probability_balance_max_error": float(balance_error),
            "ground_vs_integrated_yield_max_error": float(np.max(np.abs(ground - extracted - atomic_loss))),
        })
        rows.append(np.column_stack((
            np.full(times.shape, column + 1), times, excited, photon, ground, extracted, atomic_loss,
            remaining, closed,
        )))

        population_axis, channel_axis = axes[:, column]
        population_axis.plot(times, excited, color=BLUE, label=r"Atom excited $P_e$")
        population_axis.plot(times, photon, "--", color=ORANGE, label=r"Cavity photon $P_c$")
        population_axis.plot(times, ground, ":", color="0.3", label=r"Joint vacuum $P_{g,0}$")
        population_axis.set_title(
            case["label"] + "\n" + rf"$(\Delta,\kappa,\gamma)/g_{{\rm ref}}=({delta:g},{kappa:g},{gamma:g})$"
        )
        channel_axis.plot(times, extracted, "--", color=ORANGE, label=r"Cavity yield $B_\kappa$")
        channel_axis.plot(times, atomic_loss, color=BLUE, label=r"Atomic yield $B_\gamma$")
        channel_axis.plot(times, remaining, ":", color="0.3", label=r"Remaining $P_e+P_c$")
        channel_axis.set_xlabel(r"Time $\tau$")
        for axis in axes[:, column]:
            axis.set(xlim=(0, duration), ylim=(-0.03, 1.03))
            axis.grid(alpha=0.2)

    axes[0, 0].set_ylabel("Population")
    axes[1, 0].set_ylabel("Probability")
    handles = [line for pair in zip(axes[0, 0].lines, axes[1, 0].lines) for line in pair]
    figure.legend(handles=handles, loc="outside lower center", ncols=3)
    figure.suptitle(rf"Excitation dynamics and emission at $g/g_{{\rm ref}}={coupling:g}$")
    _save_figure(figure, output, "dissipative_dynamics")
    _save_csv(output, "dissipative_dynamics", (
        "case_id", "tau", "p_atom_excited", "p_cavity_photon", "p_joint_vacuum",
        "cavity_yield", "atomic_yield", "remaining_excitation", "closed_p_cavity_photon",
    ), np.vstack(rows))
    return records


def _parameter_map(config, x_name, y_name, duration, samples, output):
    x, y = _grid(config, x_name), _grid(config, y_name)
    metrics = np.empty((len(y), len(x), 5))
    max_peak_delta, max_time_delta, max_balance_error = 0.0, 0.0, 0.0
    for i, vertical in enumerate(y):
        for j, horizontal in enumerate(x):
            point = {**config, x_name: horizontal, y_name: vertical}
            parameters = tuple(point[name] for name in ("coupling", "detuning", "kappa", "gamma"))
            coarse_peak, coarse_time = peak_transfer(duration, *parameters, samples_per_period=samples)
            peak, time = peak_transfer(duration, *parameters, samples_per_period=2 * samples)
            cavity_yield, atomic_yield = sector_yields(duration, *parameters)
            remaining = float(np.sum(np.abs(sector_amplitudes(duration, *parameters)) ** 2))
            metrics[i, j] = (peak, time, cavity_yield, atomic_yield, remaining)
            max_peak_delta = max(max_peak_delta, abs(peak - coarse_peak))
            max_time_delta = max(max_time_delta, abs(time - coarse_time))
            max_balance_error = max(max_balance_error, abs(cavity_yield + atomic_yield + remaining - 1))

    probabilities = metrics[:, :, 0]
    x_grid, y_grid = np.meshgrid(x, y)
    mask = np.stack([probabilities >= cutoff for cutoff in THRESHOLDS], axis=-1)
    rows = np.column_stack((x_grid.ravel(), y_grid.ravel(), metrics.reshape(-1, 5), mask.reshape(-1, 3)))
    _save_csv(output, f"{y_name}_{x_name}", (
        f"{x_name}_over_g_ref", f"{y_name}_over_g_ref",
        "peak_p_cavity_photon", "peak_tau", "cavity_yield_at_window",
        "atomic_yield_at_window", "remaining_at_window", "at_least_50pct", "at_least_75pct",
        "at_least_90pct",
    ), rows)
    boundary_hits = np.count_nonzero(np.isclose(metrics[:, :, 1], duration, rtol=0, atol=PEAK_TIME_TOL))
    record = {
        "points": int(x_grid.size), "max_probability_budget_error": float(max_balance_error),
        "max_peak_probability_change_on_refinement": max_peak_delta,
        "max_peak_tau_change_on_refinement": max_time_delta,
        "window_end_maxima": int(boundary_hits),
        "point_count_at_or_above": {
            str(cutoff): int(np.count_nonzero(probabilities >= cutoff)) for cutoff in THRESHOLDS
        },
    }
    return (x, y, metrics), record


def _plot_map(results, duration, output):
    figure = Figure(figsize=(12.0, 7.0), layout="constrained")
    axes = figure.subplots(2, 3)
    x_labels = (r"Detuning $\Delta/g_{\rm ref}$", r"Cavity decay $\kappa/g_{\rm ref}$")
    y_labels = (r"Coupling $g/g_{\rm ref}$", r"Atomic decay $\gamma/g_{\rm ref}$")
    titles = ("Peak intracavity probability", r"Earliest peak time $\tau_*$", "Cavity-channel yield")
    cmaps = ("viridis", "cividis", "viridis")
    fixed_parameters = (
        r"$\kappa/g_{\rm ref}=%g,\ \gamma/g_{\rm ref}=%g$",
        r"$g/g_{\rm ref}=%g,\ \Delta/g_{\rm ref}=%g$",
    )
    for row, ((x, y, metrics), rates) in enumerate(results):
        for metric, axis in enumerate(axes[row]):
            values = metrics[:, :, metric]
            scale_max = min(duration, np.ceil(2 * values.max()) / 2) if metric == 1 else 1.0
            scale_max = max(scale_max, PEAK_TIME_TOL)
            mesh = axis.pcolormesh(
                x, y, values, cmap=cmaps[metric], vmin=0,
                vmax=scale_max, shading="auto",
                edgecolors="face", linewidth=0.5,
            )
            axis.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), xlabel=x_labels[row])
            if metric == 0:
                levels = [level for level in THRESHOLDS if values.min() < level < values.max()]
                if levels:
                    contours = axis.contour(
                        x, y, values, levels=levels,
                        colors=["white" if level == 0.5 else "black" for level in levels],
                        linestyles=[CONTOUR_STYLES[level] for level in levels],
                        linewidths=0.9,
                    )
                    axis.clabel(contours, fmt=lambda probability: f"{probability:.0%}", fontsize=8)
                axis.set_ylabel(y_labels[row])
            else:
                axis.tick_params(labelleft=False)
            colorbar = figure.colorbar(mesh, ax=axis, shrink=0.9, pad=0.02)
            colorbar.solids.set_rasterized(False)
            colorbar.solids.set_edgecolor("face")
            axis.set_title(titles[metric] + "\n" + fixed_parameters[row] % rates)
    handles = [
        Line2D([], [], color="0.25", linestyle=CONTOUR_STYLES[level], label=f"{level:.0%}")
        for level in THRESHOLDS
    ]
    figure.legend(handles=handles, ncols=3, title="Peak intracavity probability contours",
                  loc="outside lower center")
    figure.suptitle(rf"Transfer and extraction within $0\leq\tau\leq{duration:g}$")
    _save_figure(figure, output, "transfer_maps")


def _optimize_rate(rates, sampled, objective):
    candidates = [(float(sampled[0]), float(rates[0])), (float(sampled[-1]), float(rates[-1]))]
    indices = np.flatnonzero((sampled[1:-1] > sampled[:-2]) & (sampled[1:-1] >= sampled[2:])) + 1
    for index in indices:
        fit = minimize_scalar(
            lambda rate: -objective(rate),
            bounds=(rates[index - 1], rates[index + 1]), method="bounded",
            options={"xatol": 1e-9},
        )
        if not fit.success:
            raise RuntimeError(f"Cavity-rate optimization failed: {fit.message}")
        candidates.append((-float(fit.fun), float(fit.x)))
    best, rate = max(candidates, key=lambda item: (item[0], -item[1]))
    return {"value": best, "kappa": rate}


def _tradeoff(config, duration, samples, output):
    coupling, detuning, gamma = (config[key] for key in ("coupling", "detuning", "gamma"))
    rates = _grid(config, "kappa")
    shorter_windows = config.get("shorter_windows", [])
    if any(not np.isfinite(time) or not 0 < time < duration for time in shorter_windows):
        raise ValueError("shorter extraction windows must lie strictly between zero and the main duration")
    windows = [*sorted(set(shorter_windows)), duration]

    def peak(rate):
        return peak_transfer(
            duration, coupling, detuning, rate, gamma, samples_per_period=2 * samples,
        )[0]

    def finite_yield(rate, window=duration):
        return float(sector_yields(window, coupling, detuning, rate, gamma)[0])

    def eventual_yield(rate):
        return asymptotic_cavity_yield(coupling, detuning, rate, gamma)

    probabilities = np.array([peak(rate) for rate in rates])
    finite = np.array([finite_yield(rate) for rate in rates])
    eventual = np.array([eventual_yield(rate) for rate in rates])
    maxima = {
        "intracavity": _optimize_rate(rates, probabilities, peak),
        "finite_window_yield": _optimize_rate(rates, finite, finite_yield),
        "infinite_time_yield": _optimize_rate(rates, eventual, eventual_yield),
    }
    for result in maxima.values():
        rate = result["kappa"]
        result.update(
            intracavity_probability=peak(rate), finite_cavity_yield=finite_yield(rate),
            infinite_cavity_yield=eventual_yield(rate),
        )

    figure = Figure(figsize=(10.0, 4.4), layout="constrained")
    axis, window_axis = figure.subplots(1, 2, sharey=True)
    axis.plot(rates, probabilities, color=BLUE, label="Peak intracavity population")
    axis.plot(rates, finite, "--", color=ORANGE, label=rf"Cavity yield at $\tau={duration:g}$")
    axis.plot(rates, eventual, ":", color="0.25", label="Infinite-time cavity yield")
    for result, color in zip(maxima.values(), (BLUE, ORANGE, "0.25"), strict=True):
        axis.plot(result["kappa"], result["value"], "o", color=color, clip_on=False, ms=4.8)
    axis.set(
        xlim=(rates[0], rates[-1]), ylim=(0, 1), xlabel=r"Cavity decay $\kappa/g_{\rm ref}$",
        ylabel="Probability", title="Intracavity transfer and extraction",
    )
    axis.grid(alpha=0.2)
    axis.legend()
    rows, window_optima = [], []
    colors = mpl.colormaps["plasma"](np.linspace(0.06, 0.73, len(windows)))
    for window, color in zip(windows, colors, strict=True):
        yield_at_window = np.array([finite_yield(rate, window) for rate in rates])
        result = _optimize_rate(rates, yield_at_window, lambda rate: finite_yield(rate, window))
        window_optima.append({"window_tau": window, **result})
        rows.append(np.column_stack((np.full_like(rates, window), rates, yield_at_window)))
        window_axis.plot(rates, yield_at_window, color=color, label=rf"$\tau={window:g}$")
        window_axis.plot(result["kappa"], result["value"], "o", color=color, clip_on=False, ms=4.8)
    window_axis.set(
        xlim=(rates[0], rates[-1]), xlabel=r"Cavity decay $\kappa/g_{\rm ref}$",
        title="Extraction by deadline",
    )
    window_axis.grid(alpha=0.2)
    window_axis.legend(ncols=2, loc="upper right")
    figure.suptitle(
        r"$g/g_{\rm ref}=%g,\ \Delta/g_{\rm ref}=%g,\ \gamma/g_{\rm ref}=%g$"
        % (coupling, detuning, gamma)
    )
    _save_figure(figure, output, "extraction_tradeoff")
    _save_csv(output, "extraction_tradeoff", (
        "kappa_over_g_ref", "peak_p_cavity_photon", "cavity_yield_at_window",
        "cavity_yield_infinite_time",
    ), np.column_stack((rates, probabilities, finite, eventual)))
    _save_csv(output, "extraction_deadlines", (
        "window_tau", "kappa_over_g_ref", "cavity_yield_at_window",
    ), np.vstack(rows))
    return {**maxima, "finite_deadline_optima": window_optima}


def run(config_file: Path, output: Path) -> dict:
    """Generate time traces, two parameter maps, and a cavity-decay optimization."""
    with config_file.open("rb") as stream:
        config = tomllib.load(stream)
    duration, points, samples = (config["window"][key] for key in (
        "duration", "trajectory_points", "samples_per_period",
    ))
    if not np.isfinite(duration) or duration <= 0 or points < 2 or samples < 2:
        raise ValueError("use a positive finite time window and at least two samples per grid")
    for directory in ("data", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    coupling_map = config["coupling_detuning"]
    decay_map = config["cavity_atomic_decay"]
    with mpl.rc_context(STYLE):
        dynamics = _dynamics(config["dynamics"], duration, samples, points, output)
        scan_g, coupling_record = _parameter_map(coupling_map, "detuning", "coupling", duration, samples, output)
        scan_loss, decay_record = _parameter_map(decay_map, "kappa", "gamma", duration, samples, output)
        _plot_map((
            (scan_g, (coupling_map["kappa"], coupling_map["gamma"])),
            (scan_loss, (decay_map["coupling"], decay_map["detuning"])),
        ), duration, output)
        tradeoff = _tradeoff(config["extraction_tradeoff"], duration, samples, output)

    summary = {
        "configuration": config, "dynamics": dynamics, "coupling_detuning": coupling_record,
        "cavity_atomic_decay": decay_record, "extraction_tradeoff": tradeoff,
        "time_extrema_root_tolerance": PEAK_TIME_TOL,
        "relative_probability_tie_tolerance": PEAK_TIE_TOL,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/open_jaynes_cummings.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/open_atom_photon"))
    args = parser.parse_args()
    run(args.config, args.output)
    print(f"Open Jaynes-Cummings experiment written to {args.output}")


if __name__ == "__main__":
    main()
