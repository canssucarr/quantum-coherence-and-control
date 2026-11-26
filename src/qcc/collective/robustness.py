"""Measure dark-state leakage and controlled release of one stored excitation."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.linalg import expm
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.sparse.linalg import expm_multiply

from qcc.atom_photon.experiment import STYLE, _save_csv, _save_figure

from .model import DARK, evolve_two, populations


# Reduced state: P_B, P_D, Re(rho_BD), Im(rho_BD), collective and independent counts.
STORED = np.array([0., 1., 0., 0., 0., 0.])
BRIGHT_START = np.array([1., 0., 0., 0., 0., 0.])
COLOR = ("#0072B2", "#D55E00", "#009E73", "#7F3C8D")
LINE = ("-", "--", "-.", ":")
LABELS = {
    "mismatch": r"Mismatch $\delta/\Gamma_{\mathrm{ref}}$",
    "imbalance": r"Coupling imbalance $\epsilon$",
    "dephasing": r"Local dephasing $\phi/\Gamma_{\mathrm{ref}}$",
    "independent": r"Independent loss $\gamma_i/\Gamma_{\mathrm{ref}}$",
}
TRAJECTORY_CASES = {
    "mismatch": 0.35, "imbalance": 0.8, "dephasing": 0.12, "independent": 0.08,
}


def reduced_generator(*, mismatch=0., imbalance=0., dephasing=0., independent=0.):
    """One-excitation generator for fully correlated collective loss of rate 1 per site."""
    shared = 2 / (1 + imbalance**2)
    bright, dark, cross = shared, shared * imbalance**2, shared * imbalance
    decoherence = 0.5 * (bright + dark) + independent
    return np.array([
        [-bright - independent - dephasing, dephasing, -cross, -mismatch, 0, 0],
        [dephasing, -dark - independent - dephasing, -cross, mismatch, 0, 0],
        [-cross / 2, -cross / 2, -decoherence, 0, 0, 0],
        [mismatch / 2, -mismatch / 2, 0, -decoherence - 2 * dephasing, 0, 0],
        [bright, dark, 2 * cross, 0, 0, 0],
        [independent, independent, 0, 0, 0, 0],
    ])


def _state(matrix, time, initial=STORED):
    return expm(time * matrix) @ initial


def _trajectory(matrix, times, initial=STORED):
    return expm_multiply(
        matrix, initial, start=times[0], stop=times[-1], num=times.size,
        traceA=np.trace(matrix),
    )


def _crossing(matrix, times, trajectory, index, target, *, increasing=False, initial=STORED):
    direction = 1 if increasing else -1
    hits = np.flatnonzero(direction * (trajectory[:, index] - target) >= 0)
    if not hits.size:
        return None
    right = hits[0]
    if not right:
        return float(times[0])

    def residual(time):
        return _state(matrix, time, initial)[index] - target

    lower, upper = times[right - 1], times[right]
    # expm and expm_multiply can straddle a target at the same sampled time.
    if abs(residual(lower)) < 1e-13:
        return float(lower)
    if abs(residual(upper)) < 1e-13:
        return float(upper)
    return float(brentq(residual, lower, upper, xtol=1e-11))


def _flux_peak(matrix, times, trajectory, initial=STORED, *, shared_only=False):
    flux_row = matrix[4] if shared_only else matrix[4] + matrix[5]
    flux = trajectory @ flux_row
    endpoints = [(float(times[0]), float(flux[0])), (float(times[-1]), float(flux[-1]))]
    candidates = endpoints.copy()
    for index in find_peaks(flux)[0]:
        optimum = minimize_scalar(
            lambda time: -(flux_row @ _state(matrix, time, initial)), method="bounded",
            bounds=(times[index - 1], times[index + 1]), options={"xatol": 1e-11},
        )
        if not optimum.success:
            raise RuntimeError("Could not locate an emission maximum")
        candidates.append((float(optimum.x), float(-optimum.fun)))
    return max(candidates, key=lambda point: (point[1], -point[0]))


def _fit_slow_rates():
    """Fit total excited population after the faster amplitude pole has decayed."""
    rows = []
    for delta in np.linspace(0.025, 0.96, 48):
        gap = np.sqrt(1 - delta**2)
        exact_rate = delta**2 / (1 + gap)
        begin = max(16 / gap, 0.2 / exact_rate)
        times = np.linspace(begin, begin + 2 / exact_rate, 17)
        matrix = reduced_generator(mismatch=delta)
        survival = np.array([_state(matrix, time)[:2].sum() for time in times])
        fit = -np.polyfit(times - begin, np.log(survival), 1)[0]
        weak_rate = delta**2 / 2
        rows.append((delta, begin, times[-1], exact_rate, fit, weak_rate,
                     abs(fit / exact_rate - 1), abs(weak_rate / exact_rate - 1)))
    return np.array(rows)


def _dark_mechanisms(output):
    horizon = 40.
    times = np.linspace(0, horizon, 241)
    figure = Figure(figsize=(9.1, 6.3), layout="constrained")
    axes = figure.subplots(2, 2, sharex=True).ravel()
    traces, lifetimes, checks, examples = [], [], [], []
    grid_by_mechanism = {
        "mismatch": np.linspace(0, 1.6, 41),
        "imbalance": np.linspace(0, 1, 41),
        "dephasing": np.linspace(0, 0.6, 41),
        "independent": np.linspace(0, 0.4, 41),
    }
    for mechanism, (key, strength) in enumerate(TRAJECTORY_CASES.items()):
        matrix = reduced_generator(**{key: strength})
        trajectory = _trajectory(matrix, times)
        bright, dark, _, imag, shared, independent = trajectory.T
        flux = trajectory @ (matrix[4] + matrix[5])
        for axis, series in zip(axes, (dark, bright, shared + independent, flux), strict=True):
            axis.plot(times, series, color=COLOR[mechanism], linestyle=LINE[mechanism],
                      label=f"{LABELS[key]} = {strength:g}")
        traces.append(np.column_stack((
            np.full(times.shape, mechanism), times, bright, dark, 1 - bright - dark,
            shared, independent, flux, (bright - dark) / 2, -imag,
        )))
        peak_time, peak_flux = _flux_peak(matrix, times, trajectory)
        density, total = evolve_two(times, DARK, rtol=2e-12, atol=2e-14, **{key: strength})
        check = np.column_stack((bright, dark, 1 - bright - dark, shared + independent))
        full = np.column_stack((populations(density), total))
        checks.append(float(np.max(np.abs(check - full))))
        examples.append({
            "mechanism": key, "strength": strength, "dark_at_horizon": float(dark[-1]),
            "peak_bright": float(bright.max()), "peak_flux": peak_flux, "peak_flux_tau": peak_time,
            "emitted_collective": float(shared[-1]), "emitted_independent": float(independent[-1]),
            "first_dark_1_over_e_tau": _crossing(matrix, times, trajectory, 1, 1 / np.e),
        })
        for value in grid_by_mechanism[key]:
            matrix = reduced_generator(**{key: value})
            trajectory = _trajectory(matrix, times)
            peak_time, peak_flux = _flux_peak(matrix, times, trajectory)
            crossing = _crossing(matrix, times, trajectory, 1, 1 / np.e)
            plateau = (1 + value**2)**-2 if key == "imbalance" else float(value == 0)
            lifetimes.append((
                mechanism, value, np.nan if crossing is None else crossing, trajectory[-1, 1],
                plateau, peak_flux, peak_time, trajectory[-1, 4], trajectory[-1, 5],
                np.max(np.abs(trajectory[:, [0, 1, 4, 5]].sum(axis=1) - 1)),
            ))

    for axis, label in zip(axes, (
        r"Target survival $P_D$", r"Symmetric-state population $P_B$",
        "Integrated emission", r"Radiative flux $J/\Gamma_{\mathrm{ref}}$",
    ), strict=True):
        axis.set(ylabel=label, xlim=(0, horizon))
        axis.grid(alpha=0.2)
    for axis in axes[2:]:
        axis.set_xlabel(r"Dimensionless time $\tau$")
    figure.legend(handles=axes[0].lines, ncols=2, loc="outside lower center")
    _save_figure(figure, output, "dark_mechanisms")
    _save_csv(output, "dark_mechanisms", (
        "mechanism_id", "tau", "p_bright", "p_dark", "p_gg", "i_collective", "i_independent",
        "radiative_flux", "re_rho_eg_ge", "im_rho_eg_ge",
    ), np.vstack(traces))
    lifetime_data = np.array(lifetimes)
    _save_csv(output, "dark_lifetimes", (
        "mechanism_id", "strength", "first_p_dark_1_over_e_tau", "p_dark_at_horizon",
        "analytic_p_dark_plateau", "peak_flux", "peak_flux_tau", "i_collective_at_horizon",
        "i_independent_at_horizon", "balance_error_max",
    ), lifetime_data)
    return lifetime_data, {
        "horizon_tau": horizon, "mechanism_ids": list(TRAJECTORY_CASES), "examples": examples,
        "max_reduced_vs_full_abs_error": max(checks),
        "max_probability_balance_error": float(lifetime_data[:, -1].max()),
        "coupling_example_plateau": (1 + TRAJECTORY_CASES["imbalance"]**2)**-2,
    }


def _vector_colorbar(figure, mesh, axis, label):
    bar = figure.colorbar(mesh, ax=axis, label=label)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")


def _robustness(output):
    lifetime, summary = _dark_mechanisms(output)
    leakage = _fit_slow_rates()
    _save_csv(output, "dark_leakage_rates", (
        "mismatch_over_gamma_ref", "fit_tau_start", "fit_tau_stop", "exact_slow_rate",
        "fitted_rate", "weak_rate", "fit_relative_error", "weak_relative_error",
    ), leakage)
    delta = np.linspace(0, 1.6, 65)
    dephasing = np.linspace(0, 0.6, 49)
    deadline = 20.
    dark = np.array([[_state(reduced_generator(mismatch=d, dephasing=p), deadline)[1]
                      for d in delta] for p in dephasing])
    x, y = np.meshgrid(delta, dephasing)
    _save_csv(output, "dark_robustness_map", (
        "mismatch_over_gamma_ref", "dephasing_over_gamma_ref", "p_dark_at_tau_20",
    ), np.column_stack((x.ravel(), y.ravel(), dark.ravel())))
    figure = Figure(figsize=(12.1, 3.9), layout="constrained")
    first, second, third = figure.subplots(1, 3)
    for index, key in enumerate(TRAJECTORY_CASES):
        selection = lifetime[lifetime[:, 0] == index]
        first.plot(selection[:, 1], selection[:, 2], color=COLOR[index], linestyle=LINE[index],
                   label=LABELS[key].split(" $")[0])
    first.set(xlabel="Perturbation strength", ylabel=r"First $P_D=1/e$ time $\tau$",
              ylim=(0, summary["horizon_tau"]), title=r"Storage lifetime within $\tau\leq40$")
    first.legend(fontsize=8)
    second.plot(leakage[:, 0], leakage[:, 3], color=COLOR[0], label="Exact slow pole")
    second.plot(leakage[:, 0], leakage[:, 5], "--", color=COLOR[1], label=r"$\delta^2/\Gamma_B$")
    second.plot(leakage[::4, 0], leakage[::4, 4], "o", mfc="none", color="0.25",
                label="Numerical tail fit")
    second.set(xscale="log", yscale="log", xlabel=LABELS["mismatch"],
               ylabel=r"Population decay rate $/\Gamma_{\mathrm{ref}}$", title="Mismatch-induced leakage")
    second.legend(fontsize=8)
    mesh = third.pcolormesh(x, y, dark, vmin=0, vmax=1, cmap="viridis",
                            edgecolors="face", linewidth=0.5)
    contour = third.contour(x, y, dark, levels=[0.1, 0.5, 0.9], colors="white", linewidths=0.8)
    third.clabel(contour, fmt="%.1f", fontsize=8)
    third.set(xlabel=LABELS["mismatch"], ylabel=LABELS["dephasing"],
              title=rf"Target survival at $\tau={deadline:g}$")
    _vector_colorbar(figure, mesh, third, r"$P_D$")
    for axis in (first, second):
        axis.grid(alpha=0.2)
    _save_figure(figure, output, "dark_robustness")
    summary.update({
        "map_horizon_tau": deadline, "map_points": int(dark.size),
        "nominal_bright_rate": 2.0, "max_tail_fit_relative_error": float(leakage[:, 6].max()),
        "largest_sample_delta_with_weak_error_at_most_5pct": float(leakage[leakage[:, 7] <= 0.05, 0].max()),
        "weak_rate_relative_error_at_delta_0p96": float(leakage[-1, 7]),
    })
    return summary


def _release_trace(times, onset, width, mismatch, independent):
    idle = reduced_generator(independent=independent)
    mixing = reduced_generator(independent=independent, mismatch=mismatch)
    wait_state = _state(idle, onset)
    switch_off = _state(mixing, width, wait_state)
    rows = []
    for time in times:
        if time < onset:
            rows.append(_state(idle, time))
        elif time <= onset + width:
            rows.append(_state(mixing, time - onset, wait_state))
        else:
            rows.append(_state(idle, time - onset - width, switch_off))
    return np.array(rows)


def _release(output):
    onset, width, mismatch, post_trigger = 4., 3., 1., 8.
    weak_loss = 0.06
    times = np.linspace(0., onset + post_trigger, 301)
    figure = Figure(figsize=(12, 3.75), layout="constrained")
    flux_axis, storage_axis, map_axis = figure.subplots(1, 3)
    idle = reduced_generator()
    static = reduced_generator(mismatch=mismatch)
    cases = (
        ("Bright decay", _trajectory(idle, times, BRIGHT_START)),
        ("Stored, protected", _trajectory(idle, times)),
        ("Static mixing", _trajectory(static, times)),
        ("Scheduled mixing", _release_trace(times, onset, width, mismatch, 0.)),
    )
    rows = []
    for index, (label, trajectory) in enumerate(cases):
        collective_flux = trajectory @ idle[4]
        flux_axis.plot(times, collective_flux, color=COLOR[index], linestyle=LINE[index], label=label)
        storage_axis.plot(times, trajectory[:, 1], color=COLOR[index], linestyle=LINE[index])
        rows.append(np.column_stack((np.full(times.shape, index), times, trajectory, collective_flux)))
    _save_csv(output, "dark_release_traces", (
        "case_id", "tau", "p_bright", "p_dark", "re_rho_bd", "im_rho_bd",
        "i_collective", "i_independent", "collective_flux",
    ), np.vstack(rows))
    scan_strength = np.linspace(0, 2.5, 51)
    scan_onset = np.linspace(0, 8, 41)
    scan = []
    examples = {}
    for rate in (0., weak_loss):
        idle_at_rate = reduced_generator(independent=rate)
        # Idle storage has no shared flux. The later one-excitation trajectory
        # scales exactly with the remaining initial excitation at trigger time.
        pulse_grid = np.linspace(0, width, 151)
        per_strength = []
        for delta in scan_strength:
            mixing = reduced_generator(mismatch=delta, independent=rate)
            pulse = _trajectory(mixing, pulse_grid)
            peak_time, peak_flux = _flux_peak(mixing, pulse_grid, pulse, shared_only=True)
            end = _state(idle_at_rate, post_trigger - width, pulse[-1])
            per_strength.append((peak_time, peak_flux, end))
        for start in scan_onset:
            storage = np.exp(-rate * start)
            for delta, (peak_time, peak_flux, end) in zip(scan_strength, per_strength, strict=True):
                bright, dark, _, _, shared, independent = end * storage
                independent += 1 - storage
                scan.append((rate, start, delta, peak_time + start if peak_flux > 0 else np.nan,
                             peak_flux * storage, shared, independent, bright + dark, dark))
        mixing = reduced_generator(mismatch=mismatch, independent=rate)
        pulse = _trajectory(mixing, pulse_grid, _state(idle_at_rate, onset))
        wait_state = _state(idle_at_rate, onset)
        peak_latency, peak_flux = _flux_peak(mixing, pulse_grid, pulse, wait_state, shared_only=True)
        delay = _crossing(
            mixing, pulse_grid, pulse, 4, 0.05, increasing=True, initial=wait_state,
        )
        end = _state(idle_at_rate, post_trigger - width, pulse[-1])
        examples[str(rate)] = {
            "peak_collective_flux": peak_flux, "peak_tau": onset + peak_latency,
            "peak_latency_from_trigger": peak_latency,
            "tau_at_5pct_collective_emission": None if delay is None else onset + delay,
            "dark_before_trigger": float(wait_state[1]),
            "first_dark_1_over_e_tau": (
                1 / rate if wait_state[1] < 1 / np.e else None
            ),
            "collective_emission_at_deadline": float(end[4]), "independent_emission_at_deadline": float(end[5]),
            "remaining_dark_at_deadline": float(end[1]), "remaining_excitation_at_deadline": float(end[:2].sum()),
        }
        if wait_state[1] >= 1 / np.e:
            crossing = _crossing(mixing, pulse_grid, pulse, 1, 1 / np.e, initial=wait_state)
            if crossing is None and rate > 0 and end[1] <= 1 / np.e:
                crossing = width + np.log(np.e * pulse[-1, 1]) / rate
            if crossing is not None:
                examples[str(rate)]["first_dark_1_over_e_tau"] = onset + float(crossing)
    scan_data = np.array(scan)
    _save_csv(output, "dark_release_scan", (
        "independent_rate", "onset_tau", "mismatch_over_gamma_ref", "peak_tau", "peak_collective_flux",
        "i_collective_at_deadline", "i_independent_at_deadline", "remaining_at_deadline",
        "p_dark_at_deadline",
    ), scan_data)
    rate_selection = scan_data[scan_data[:, 0] == weak_loss]
    shared = rate_selection[:, 5].reshape(scan_onset.size, scan_strength.size)
    mesh = map_axis.pcolormesh(scan_strength, scan_onset, shared, cmap="viridis", vmin=0, vmax=1,
                               edgecolors="face", linewidth=0.5)
    _vector_colorbar(figure, mesh, map_axis, r"$I_{\mathrm{coll}}$")
    map_axis.set(xlabel=LABELS["mismatch"], ylabel=r"Trigger time $\tau_{\mathrm{on}}$",
                 title=rf"Shared yield with $\gamma_i/\Gamma_{{\mathrm{{ref}}}}={weak_loss:g}$")
    sampled_optima = []
    for rate in (0., weak_loss):
        for start in (0., onset, scan_onset[-1]):
            selection = scan_data[(scan_data[:, 0] == rate) & (scan_data[:, 1] == start)]
            best = selection[np.argmax(selection[:, 5])]
            sampled_optima.append({
                "independent_over_gamma_ref": float(rate), "trigger_tau": float(start),
                "mismatch_over_gamma_ref": float(best[2]), "peak_collective_flux": float(best[4]),
                "i_collective_at_deadline": float(best[5]),
            })
    map_axis.axvline(sampled_optima[-1]["mismatch_over_gamma_ref"], color="white", ls="--", lw=1)
    for axis in (flux_axis, storage_axis):
        axis.axvspan(onset, onset + width, color="0.85", alpha=0.5, zorder=0)
        axis.set(xlabel=r"Dimensionless time $\tau$", xlim=(0, times[-1]))
        axis.grid(alpha=0.2)
    flux_axis.set(ylabel=r"Shared flux $J_{\mathrm{coll}}/\Gamma_{\mathrm{ref}}$", title="When excitation is released")
    flux_axis.legend(fontsize=7.5)
    storage_axis.set(ylabel=r"Target survival $P_D$", title="Protection during the hold")
    _save_figure(figure, output, "dark_release")

    # Verify the scheduled boundary conditions with the full density solver.
    held, first_count = evolve_two([0., onset], DARK, independent=weak_loss)
    mixed, second_count = evolve_two([0., width], held[-1], mismatch=mismatch, independent=weak_loss)
    final, third_count = evolve_two([0., post_trigger - width], mixed[-1], independent=weak_loss)
    reduced_final = _release_trace([onset + post_trigger], onset, width, mismatch, weak_loss)[0]
    full_check = np.r_[populations(final[-1])[:2], first_count[-1] + second_count[-1] + third_count[-1]]
    reduced_check = np.r_[reduced_final[:2], reduced_final[4:].sum()]
    return {
        "trace_case_ids": [case[0] for case in cases], "trigger_tau": onset, "pulse_width_tau": width,
        "pulse_mismatch_over_gamma_ref": mismatch, "deadline_after_trigger_tau": post_trigger,
        "independent_rates": [0., weak_loss], "examples_by_independent_rate": examples,
        "bright_baseline_peak_flux": 2., "static_mixing_peak_tau": 2.,
        "static_mixing_peak_flux": float(2 * np.exp(-2)),
        "scan_points": scan_data.shape[0],
        "sampled_yield_optima": sampled_optima,
        "max_scan_probability_balance_error": float(np.max(np.abs(scan_data[:, 5:8].sum(axis=1) - 1))),
        "scheduled_reduced_vs_full_final_abs_error": float(np.max(np.abs(full_check - reduced_check))),
    }


def run(output):
    for folder in ("data", "figures"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        results = {"robustness": _robustness(output), "release": _release(output)}
    for name, result in results.items():
        (output / f"{name}.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/collective"))
    args = parser.parse_args()
    run(args.output)
    print(f"Dark-state robustness and release results written to {args.output}")


if __name__ == "__main__":
    main()
