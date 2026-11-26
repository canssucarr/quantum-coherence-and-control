"""Generate the Larmor, Rabi, gate-error and relaxation studies."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure
from qcc.core import evolve_ivp, evolve_lindblad, pure_density

from .model import EXCITED, GROUND, PROTON_GAMMA, X, Y, Z, bloch, rotation, spin_collapses, spin_hamiltonian


PLUS_X = (GROUND + EXCITED) / np.sqrt(2)
COLORS = (BLUE, ORANGE, "#00866C", "#7A5195")
STYLES = ("-", "--", "-.", ":")
TIME_UNIT = "ms"


def rabi_probability(times, drive, detuning):
    """Analytical probability to excite |0> under a constant transverse drive."""
    half_angle = np.asarray(times) / 2
    generalized = np.hypot(drive, detuning)
    return (drive * half_angle * np.sinc(generalized * half_angle / np.pi))**2


def unitary_pulse_metrics(duration, drive, detuning, phase):
    """Inversion and Haar-average fidelity to an ideal X(pi) pulse."""
    inversion = rabi_probability(duration, drive, detuning)
    average = (1 + 2 * inversion * np.cos(phase)**2) / 3
    return inversion, average


def channel_gate_fidelity(duration, drive, detuning, phase, *, t1=np.inf, tphi=np.inf):
    """Average output fidelity to X(pi) over the six cardinal Bloch states."""
    target = rotation(np.pi)
    hamiltonian = spin_hamiltonian(detuning=detuning, drive=drive, phase=phase)
    jumps = spin_collapses(t1=t1, tphi=tphi)
    overlaps = []
    for pauli in (X, Y, Z):
        for state in np.linalg.eigh(pauli)[1].T:
            output = evolve_lindblad(hamiltonian, pure_density(state), [duration], jumps)[0][0]
            expected_state = target @ state
            overlaps.append(float(np.vdot(expected_state, output @ expected_state).real))
    return float(np.mean(overlaps))


def gaussian_ensemble_contrast(times, standard_deviation, points=64):
    """Gauss–Hermite average of phase factors from static Gaussian offsets."""
    nodes, weights = hermgauss(points)
    phases = np.outer(times, np.sqrt(2) * standard_deviation * nodes)
    return (np.cos(phases) @ weights / np.sqrt(np.pi))


def _larmor(output):
    duration = 4*np.pi
    times = np.linspace(0, duration, 401)
    fields = np.linspace(.5, 8, 16)
    angles = (0., np.pi/3, np.pi/2)
    labels = (r"Polar state, $|0\rangle$", r"Tilted, $\theta=\pi/3$", r"Equatorial, $|+x\rangle$")
    sample_field = 1 / PROTON_GAMMA
    max_error = 0.
    rows = []

    figure = Figure(figsize=(12.2, 3.9), layout="constrained")
    sphere = figure.add_subplot(131, projection="3d")
    projection = figure.add_subplot(132)
    calibration = figure.add_subplot(133)
    azimuth = np.linspace(0, 2*np.pi, 100)
    for polar in np.linspace(np.pi/6, 5*np.pi/6, 5):
        sphere.plot(np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth),
                    np.full(azimuth.shape, np.cos(polar)), color=".83", lw=.65)
    polar_grid = np.linspace(0, np.pi, 40)
    for heading in np.linspace(0, 2*np.pi, 10, endpoint=False):
        sphere.plot(np.sin(polar_grid)*np.cos(heading), np.sin(polar_grid)*np.sin(heading),
                    np.cos(polar_grid), color=".84", lw=.55)
    for index, (angle, label) in enumerate(zip(angles, labels, strict=True)):
        state = np.array([np.cos(angle/2), np.sin(angle/2)], dtype=complex)
        # For a positive proton gyromagnetic ratio, H_lab/hbar = -gamma B Z/2.
        trajectory = evolve_ivp(spin_hamiltonian(detuning=-1.), state, times)
        vectors = bloch(pure_density(trajectory))
        expected = np.column_stack((np.sin(angle)*np.cos(times), -np.sin(angle)*np.sin(times),
                                    np.full(times.shape, np.cos(angle))))
        max_error = max(max_error, float(np.max(np.abs(vectors - expected))))
        rows.append(np.column_stack((np.full(times.shape, angle), times, vectors, expected)))
        sphere.plot(*vectors.T, color=COLORS[index], lw=1.8, label=label)
        sphere.scatter(*vectors[0], s=18, color=COLORS[index], depthshade=False)
        if index == 1:
            for component, (color, style, symbol) in enumerate(zip(
                COLORS[:3], STYLES[:3], ("x", "y", "z"), strict=True
            )):
                projection.plot(times, vectors[:, component], style, color=color, label=symbol)

    field_results = []
    for field in fields:
        angular_frequency = PROTON_GAMMA * field
        trajectory = evolve_ivp(spin_hamiltonian(detuning=-angular_frequency), PLUS_X, times)
        xy = bloch(pure_density(trajectory))[:, :2]
        measured = np.polyfit(times, np.unwrap(np.angle(xy[:, 0]+1j*xy[:, 1])), 1)[0]
        field_results.append((field, -angular_frequency, measured))
    field_results = np.array(field_results)
    calibration.plot(fields, -field_results[:, 1], color=BLUE, label=r"$\gamma_p B$")
    calibration.plot(fields, -field_results[:, 2], "o", mfc="white", mec=ORANGE, ms=3.5,
                     label="Numerical phase fit")
    sphere.set(xlabel="x", ylabel="y", zlabel="z", title="Bloch trajectories")
    sphere.set_box_aspect((1, 1, 1))
    sphere.set_xticks([-1, 0, 1])
    sphere.set_yticks([-1, 0, 1])
    sphere.set_zticks([-1, 0, 1])
    sphere.view_init(elev=21, azim=32)
    species_lines, species_labels = sphere.get_legend_handles_labels()
    figure.legend(species_lines, species_labels, loc="outside lower left", ncols=3, fontsize=8)
    projection.set(title=r"Tilted input at $\gamma_p B=1$ rad/ms", xlabel=f"Time ({TIME_UNIT})",
                   ylabel="Pauli expectation")
    projection.legend(loc="lower right", ncols=3)
    calibration.set(title="Proton Larmor frequency", xlabel=r"Field magnitude ($\mu$T)",
                    ylabel="Angular frequency magnitude (rad/ms)")
    calibration.legend()
    for axis in (projection, calibration):
        axis.grid(alpha=.2)
    _save_figure(figure, output, "spin_larmor")
    _save_csv(output, "larmor", ("initial_polar_rad", "time_ms", "x", "y", "z",
                               "x_exact", "y_exact", "z_exact"), np.vstack(rows))
    _save_csv(output, "larmor_field", ("field_uT", "signed_omega_exact_rad_per_ms",
                                     "signed_omega_fit_rad_per_ms"), field_results)
    return {
        "trajectory_field_uT": float(sample_field), "larmor_magnitude_rad_per_ms": 1.,
        "max_bloch_difference": max_error,
        "max_frequency_fit_error_rad_per_ms": float(np.max(np.abs(np.diff(field_results[:, 1:], axis=1)))),
    }


def _rabi(output):
    times = np.linspace(0, 4*np.pi, 401)
    cases = ((0., np.inf, np.inf, "Resonant"), (1., np.inf, np.inf, "Detuned"),
             (0., 8., 12., "Resonant with loss"), (1., 8., 12., "Detuned with loss"))
    figure = Figure(figsize=(9, 4.15), layout="constrained")
    population, phase_plot = figure.subplots(1, 2)
    rows = []
    errors = []
    peak_examples = {}
    for index, (detuning, t1, tphi, label) in enumerate(cases):
        states, _ = evolve_lindblad(
            spin_hamiltonian(detuning=detuning, drive=1.), pure_density(GROUND), times,
            spin_collapses(t1=t1, tphi=tphi),
        )
        observed = states[:, 1, 1].real
        predicted = rabi_probability(times, 1., detuning)
        if np.isinf(t1):
            errors.append(float(np.max(np.abs(observed - predicted))))
            population.plot(times[::25], predicted[::25], "o", mfc="white", ms=3,
                            mec=COLORS[index], label="Analytical" if index == 0 else None)
        population.plot(times, observed, STYLES[index], color=COLORS[index], label=label)
        rows.append(np.column_stack((np.full(times.shape, index), times, observed, predicted)))
        noisy_at_pi = evolve_lindblad(
            spin_hamiltonian(detuning=detuning, drive=1.), pure_density(GROUND), [np.pi],
            spin_collapses(t1=t1, tphi=tphi),
        )[0][0, 1, 1].real
        peak_examples[label] = {
            "detuning_rad_per_ms": detuning, "inversion_at_nominal_pi": float(noisy_at_pi),
            "average_fidelity_to_X_pi": channel_gate_fidelity(np.pi, 1., detuning, 0., t1=t1, tphi=tphi),
        }
    phases = np.linspace(0, 2*np.pi, 201)
    outputs = np.array([rotation(np.pi/2, phase=phase) @ GROUND for phase in phases])
    vectors = bloch(pure_density(outputs))
    phase_plot.plot(phases/np.pi, vectors[:, 0], color=BLUE, label=r"$⟨X⟩$")
    phase_plot.plot(phases/np.pi, vectors[:, 1], "--", color=ORANGE, label=r"$⟨Y⟩$")
    phase_plot.plot(phases/np.pi, vectors[:, 2], ":", color=COLORS[2], label=r"$⟨Z⟩$")
    population.axvline(np.pi/2, color=".68", lw=.8)
    population.axvline(np.pi, color=".68", lw=.8)
    population.set(title="Driven population at 1 rad/ms", xlabel=f"Pulse duration ({TIME_UNIT})",
                   ylabel="Excited-state probability", xlim=(0., times[-1]))
    population.legend(fontsize=8, ncols=3, loc="upper center", bbox_to_anchor=(.5, -.22))
    phase_plot.set(title=r"Phase of a resonant $\pi/2$ pulse", xlabel=r"Drive phase $\phi/\pi$",
                   ylabel="Final Pauli expectation")
    phase_plot.legend(ncols=3, loc="lower right")
    for axis in (population, phase_plot):
        axis.grid(alpha=.2)
    _save_figure(figure, output, "spin_rabi")
    _save_csv(output, "rabi", ("case_id", "time_ms", "excited_probability", "closed_prediction"),
              np.vstack(rows))
    _save_csv(output, "pulse_phase", ("phase_rad", "x", "y", "z"),
              np.column_stack((phases, vectors)))
    return {"cases": peak_examples, "max_closed_probability_error": max(errors)}


def _pulse_maps(output):
    amplitude = np.linspace(-.4, .4, 61)
    duration = np.linspace(-.4, .4, 61)
    frequency = np.linspace(-1.5, 1.5, 61)
    phase = np.linspace(-np.pi, np.pi, 61)
    figure = Figure(figsize=(10.9, 6.2), layout="constrained")
    axes = figure.subplots(2, 3)
    purple = "#7A5195"
    rows = []
    metric_error = 0.
    cases = (
        ("Amplitude and duration", amplitude, duration, "Drive amplitude error (%)", "Duration error (%)"),
        ("Amplitude and detuning", amplitude, frequency, "Drive amplitude error (%)", "Detuning (rad/ms)"),
        ("Drive phase and detuning", phase, frequency, r"Drive phase $\phi/\pi$", "Detuning (rad/ms)"),
    )
    for index, (title, horizontal, vertical, x_label, y_label) in enumerate(cases):
        first, second = np.meshgrid(horizontal, vertical)
        if index == 0:
            drive_grid, time_grid, detuning_grid, phase_grid = 1+first, np.pi*(1+second), first*0, first*0
        elif index == 1:
            drive_grid, time_grid, detuning_grid, phase_grid = 1+first, first*0+np.pi, second, first*0
        else:
            drive_grid, time_grid, detuning_grid, phase_grid = first*0+1, first*0+np.pi, second, first
        inversion, avg_gate = unitary_pulse_metrics(time_grid, drive_grid, detuning_grid, phase_grid)
        rows.append(np.column_stack(tuple(np.ravel(values) for values in (
            first*0+index, drive_grid, time_grid, detuning_grid, phase_grid, inversion, avg_gate,
        ))))
        for row in (10, 35, 50):
            for col in (10, 35, 50):
                duration_val, drive_val, detuning_val, phase_val = (
                    mat[row, col] for mat in (time_grid, drive_grid, detuning_grid, phase_grid)
                )
                unitary = expm(-1j*duration_val*spin_hamiltonian(
                    detuning=detuning_val, drive=drive_val, phase=phase_val
                ))
                inversion_num = abs(np.vdot(EXCITED, unitary @ GROUND))**2
                overlap = np.trace(rotation(np.pi).conj().T @ unitary)
                avg_num = (2 + abs(overlap)**2)/6
                metric_error = max(metric_error, abs(inversion_num-inversion[row, col]),
                                   abs(avg_num-avg_gate[row, col]))
        horizontal_plot = horizontal*100 if index < 2 else horizontal/np.pi
        vertical_plot = vertical*100 if index == 0 else vertical
        for row, measure in enumerate((inversion, avg_gate)):
            axis = axes[row, index]
            mesh = axis.pcolormesh(horizontal_plot, vertical_plot, measure, shading="auto",
                                   cmap="viridis", vmin=0, vmax=1, edgecolors="face", linewidth=.52)
            if measure.min() < .9:
                axis.contour(horizontal_plot, vertical_plot, measure, [.9], colors="white",
                             linewidths=1., linestyles="--")
            axis.plot(0., 0., "+", color=purple, ms=8, mew=1.5)
            axis.set(xlabel=x_label if row == 1 else "", ylabel=y_label,
                     title=title if row == 0 else "")
            axis.set_xlim(horizontal_plot[[0, -1]])
            axis.set_ylim(vertical_plot[[0, -1]])
            if index == 2:
                colorbar = figure.colorbar(mesh, ax=axes[row, :],
                                           label=("Ground-state inversion" if row == 0 else
                                                  "Average gate fidelity"))
                colorbar.solids.set_rasterized(False)
                colorbar.solids.set_edgecolor("face")
    figure.suptitle(r"Errors in a nominal $X_\pi$ pulse (dashes mark 90%)")
    _save_figure(figure, output, "pulse_robustness")
    _save_csv(output, "pulse_maps", ("map_id", "drive_rad_per_ms", "duration_ms", "detuning_rad_per_ms",
                                   "phase_rad", "population_inversion", "average_unitary_gate_fidelity"),
              np.vstack(rows))
    return {
        "points_per_map": int(amplitude.size*frequency.size),
        "max_analytical_metric_error_vs_matrix_exponential": float(metric_error),
        "inversion_at_phase_error_pi_over_2": 1.,
        "average_gate_fidelity_at_phase_error_pi_over_2": 1/3,
    }


def _relaxation(output):
    times = np.linspace(0, 14, 351)
    sigma = .45
    cases = (
        (np.inf, np.inf, "Closed"),
        (8., np.inf, "Relaxation only"),
        (np.inf, 12., "Pure dephasing only"),
        (8., 12., "Both Markovian channels"),
    )
    figure = Figure(figsize=(12, 3.6), layout="constrained")
    long_axis, trans_axis, free_axis = figure.subplots(1, 3)
    rows = []
    reports = {}
    for index, (t1, tphi, label) in enumerate(cases):
        jumps = spin_collapses(t1=t1, tphi=tphi)
        hamiltonian = spin_hamiltonian(detuning=.6)
        relaxation = evolve_lindblad(hamiltonian, pure_density(EXCITED), times, jumps)[0][:, 1, 1].real
        pure_coherence = evolve_lindblad(hamiltonian, pure_density(PLUS_X), times, jumps)[0][:, 0, 1]
        coherence = 2 * np.abs(pure_coherence)
        r2 = .5/t1 + 1/tphi
        exact_long = np.exp(-times/t1)
        exact_trans = np.exp(-times*r2)
        fit1 = None if np.isinf(t1) else -1 / np.polyfit(times, np.log(relaxation), 1)[0]
        fit2 = None if r2 == 0 else -1 / np.polyfit(times, np.log(coherence), 1)[0]
        reports[label] = {
            "T1_ms": None if np.isinf(t1) else t1,
            "Tphi_ms": None if np.isinf(tphi) else tphi,
            "T1_fit_ms": None if fit1 is None else float(fit1),
            "T1_fit_error_ms": None if fit1 is None else float(abs(fit1-t1)),
            "T2_ms": None if r2 == 0 else 1/r2,
            "T2_fit_ms": None if fit2 is None else float(fit2),
            "T2_fit_error_ms": None if fit2 is None else float(abs(fit2-1/r2)),
            "max_population_error": float(np.max(np.abs(relaxation-exact_long))),
            "max_coherence_error": float(np.max(np.abs(coherence-exact_trans))),
        }
        if index < 2:
            long_axis.plot(times, relaxation, STYLES[index], color=COLORS[index],
                           label="No relaxation" if index == 0 else r"$T_1=8$ ms")
        trans_axis.plot(times, coherence, STYLES[index], color=COLORS[index], label=label)
        rows.append(np.column_stack((times*0+index, times, relaxation, coherence, exact_long, exact_trans)))
    static = gaussian_ensemble_contrast(times, sigma)
    static_exact = np.exp(-.5*(sigma*times)**2)
    r2 = .5/8 + 1/12
    combined = static*coherence
    exact_mix = static_exact*np.exp(-r2*times)
    t2star_static = np.sqrt(2)/sigma
    t2star_mixed = 2/(r2+np.hypot(r2, np.sqrt(2)*sigma))
    fit_log = np.polyfit(times[times < 6]**2, np.log(static[times < 6]), 1)
    fit_t2star = np.sqrt(-1/fit_log[0])
    free_axis.plot(times, static, color=BLUE, label="Static Gaussian")
    free_axis.plot(times, coherence, "--", color=COLORS[3], label="Markovian")
    free_axis.plot(times, combined, "-.", color=ORANGE, label="Combined")
    free_axis.axhline(1/np.e, color=".55", lw=.7, ls=":")
    for axis, title, ylabel in zip(
        (long_axis, trans_axis, free_axis),
        ("Longitudinal relaxation", "Transverse coherence", "Free induction with static dispersion"),
        ("Excited-state probability", r"Coherence $2|\rho_{01}|$", "Ensemble contrast"), strict=True
    ):
        axis.set(title=title, xlabel=f"Time ({TIME_UNIT})", ylabel=ylabel, xlim=(0, times[-1]),
                 ylim=(-.03, 1.04))
        axis.grid(alpha=.2)
    long_axis.legend(fontsize=8)
    trans_axis.legend(fontsize=8)
    free_axis.legend(fontsize=8)
    _save_figure(figure, output, "spin_relaxation")
    _save_csv(output, "spin_relaxation", ("case_id", "time_ms", "p_excited", "coherence",
                                        "p_excited_exact", "coherence_exact"), np.vstack(rows))
    _save_csv(output, "static_dispersion", ("time_ms", "gaussian_contrast", "gaussian_exact",
                                          "combined_contrast", "combined_exact"),
              np.column_stack((times, static, static_exact, combined, exact_mix)))
    return {
        "cases": reports,
        "static_sigma_rad_per_ms": sigma,
        "T2star_gaussian_only_ms": float(t2star_static),
        "T2star_gaussian_fit_ms": float(fit_t2star),
        "T2star_gaussian_fit_error_ms": float(abs(fit_t2star-t2star_static)),
        "combined_1_over_e_time_ms": float(t2star_mixed),
        "max_static_contrast_error": float(np.max(np.abs(static-static_exact))),
        "max_combined_contrast_error": float(np.max(np.abs(combined-exact_mix))),
    }


def run(output):
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        report = {
            "units": {"time": "ms", "angular_frequency": "rad/ms", "field": "uT"},
            "proton_gamma_rad_per_ms_per_uT": PROTON_GAMMA,
            "larmor": _larmor(output),
            "rabi": _rabi(output),
            "pulse_maps": _pulse_maps(output),
            "relaxation": _relaxation(output),
        }
    (output / "control.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
