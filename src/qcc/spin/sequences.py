"""Ramsey and Hahn echo with piecewise-constant driven Bloch dynamics."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from numpy.polynomial.hermite import hermgauss
from scipy.linalg import expm

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure


GROUND_BLOCH = np.array([0.0, 0.0, 1.0])
GREEN = "#007F65"
PURPLE = "#6A3D9A"


def _rates(t1, tphi):
    if not (t1 > 0 and tphi > 0):
        raise ValueError("T1 and Tphi must be positive or infinite")
    return 1 / t1, 0.5 / t1 + 1 / tphi


def _wait(time):
    time = np.asarray(time, dtype=float)
    if not np.all(np.isfinite(time)) or np.any(time < 0):
        raise ValueError("free-evolution times must be finite and nonnegative")
    return time


def gaussian_detunings(mean, sigma, order=32):
    """Return offsets and normalized Gauss–Hermite weights for a normal law."""
    if not (np.isfinite(mean) and np.isfinite(sigma) and sigma >= 0):
        raise ValueError("normal mean must be finite and its spread nonnegative")
    nodes, weights = hermgauss(order)
    return mean + np.sqrt(2) * sigma * nodes, weights / np.sqrt(np.pi)


def _free(state, detuning, duration, rates):
    longitudinal, transverse = rates
    x, y, z = np.moveaxis(state, -1, 0)
    c, s = np.cos(detuning * duration), np.sin(detuning * duration)
    envelope = np.exp(-transverse * duration)
    return np.stack(np.broadcast_arrays(
        envelope * (c * x - s * y),
        envelope * (s * x + c * y),
        1 + (z - 1) * np.exp(-longitudinal * duration),
    ), axis=-1)


def _pulse(state, detuning, angle, phase, drive, rates):
    axis = np.array([np.cos(phase), np.sin(phase), 0.0])
    if drive is None:
        cosine = np.cos(angle)[..., None]
        sine = np.sin(angle)[..., None]
        projection = (state @ axis)[..., None] * axis
        return cosine * state + sine * np.cross(axis, state) + (1 - cosine) * projection

    if not (np.isfinite(drive) and drive > 0):
        raise ValueError("finite-pulse drive must be positive")
    transfer = _pulse_transfer(detuning, angle / drive, drive * axis[:2], rates)
    return ((transfer[..., :3, :3] @ state[..., None])[..., 0]
            + transfer[..., :3, 3])


def _pulse_transfer(detuning, duration, drive_xy, rates):
    """Affine Bloch transfer for a fixed-duration transverse drive."""
    longitudinal, transverse = rates
    generator = np.zeros((*np.shape(detuning), 4, 4))
    hx, hy = drive_xy
    generator[..., 0, 0] = generator[..., 1, 1] = -transverse
    generator[..., 2, 2] = -longitudinal
    generator[..., 2, 3] = longitudinal
    generator[..., 0, 1], generator[..., 1, 0] = -detuning, detuning
    generator[..., 0, 2], generator[..., 2, 0] = hy, -hy
    generator[..., 1, 2], generator[..., 2, 1] = -hx, hx
    return expm(generator * duration)


def ramsey_probability(detuning, wait, phase=0.0, *, drive=None, t1=np.inf, tphi=np.inf):
    """Apply two pi/2 pulses around the chosen phase axes and measure |1>."""
    wait, detuning = _wait(wait), np.asarray(detuning, dtype=float)
    rates = _rates(t1, tphi)
    state = _pulse(GROUND_BLOCH, detuning, np.pi / 2, 0.0, drive, rates)
    state = _free(state, detuning, wait, rates)
    state = _pulse(state, detuning, np.pi / 2, phase, drive, rates)
    return (1 - state[..., 2]) / 2


def echo_bloch(detuning, wait, flip_error=0.0, *, drive=None, t1=np.inf, tphi=np.inf):
    """Return the Bloch vector just before echo readout after two equal waits.

    The refocusing pulse has area pi*(1+flip_error), varied through duration
    for a finite drive. The signed y component is the calibrated echo signal.
    """
    wait, detuning = _wait(wait), np.asarray(detuning, dtype=float)
    if not np.isfinite(flip_error) or flip_error < -1:
        raise ValueError("refocusing pulse angle must be finite and nonnegative")
    rates = _rates(t1, tphi)
    state = _pulse(GROUND_BLOCH, detuning, np.pi / 2, 0.0, drive, rates)
    state = _free(state, detuning, wait / 2, rates)
    state = _pulse(state, detuning, np.pi * (1 + flip_error), 0.0, drive, rates)
    return _free(state, detuning, wait / 2, rates)


def _ramsey(output, times, offsets, weights, drive, t1, tphi, sigma):
    detunings = np.linspace(-3, 3, 301)
    wait = 3.0
    phases = (0.0, np.pi / 2)
    fringe_rows = []
    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10.1, 4.7), layout="constrained")
        fringe, visibility = figure.subplots(1, 2)
        for phase, color, phase_label in zip(phases, (BLUE, ORANGE), ("0", r"\pi/2"), strict=True):
            ideal = ramsey_probability(detunings, wait, phase)
            exact = (1 + np.cos(detunings * wait - phase)) / 2
            finite = ramsey_probability(detunings, wait, phase, drive=drive)
            noisy = ramsey_probability(detunings, wait, phase, drive=drive, t1=t1, tphi=tphi)
            fringe_rows.append(np.column_stack((
                detunings, np.full_like(detunings, phase), exact, ideal, finite, noisy,
            )))
            fringe.plot(detunings, ideal, color=color, label=rf"Ideal $\phi={phase_label}$")
            fringe.plot(detunings, finite, "--", color=color, label=rf"Finite $\phi={phase_label}$")
        fringe.set(xlabel=r"Detuning $\Delta$ (rad/ms)", ylabel=r"$|1\rangle$ probability",
                   title="Readout phase and finite-pulse fringes", ylim=(-.025, 1.025))
        fringe.legend(ncols=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.19))

        _, transverse = _rates(t1, tphi)
        markov = np.exp(-transverse * times)
        static = np.exp(-0.5 * (sigma * times)**2)
        combined = markov * static
        ideal_prob = ramsey_probability(offsets, times[:, None], t1=t1, tphi=tphi) @ weights
        finite_prob = [
            ramsey_probability(offsets, times[:, None], phase, drive=drive, t1=t1, tphi=tphi) @ weights
            for phase in (0, np.pi, np.pi / 2, 3 * np.pi / 2)
        ]
        finite_visibility = np.hypot(finite_prob[0] - finite_prob[1], finite_prob[2] - finite_prob[3])
        visibility.plot(times, markov, color=BLUE, label="Markovian")
        visibility.plot(times, static, "-.", color=GREEN, label="Static Gaussian")
        visibility.plot(times, combined, "--", color=ORANGE, label="Combined, ideal pulses")
        visibility.plot(times, finite_visibility, ":", color=PURPLE, label="Combined, finite pulses")
        visibility.set(xlabel="Free evolution (ms)", ylabel="Fringe visibility",
                       title="Relaxation and inhomogeneity", ylim=(-.025, 1.025))
        visibility.legend(ncols=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.19))
        for axis in (fringe, visibility):
            axis.grid(alpha=.2)
        _save_figure(figure, output, "ramsey_interferometry")

    fringes = np.vstack(fringe_rows)
    _save_csv(output, "ramsey_fringes", (
        "detuning_rad_per_ms", "phase_rad", "ideal_analytic_probability", "ideal_numerical_probability",
        "finite_pulse_probability", "finite_pulse_markov_probability",
    ), fringes)
    _save_csv(output, "ramsey_visibility", (
        "wait_ms", "markov_contrast", "static_contrast", "combined_analytic_contrast",
        "combined_quadrature_contrast", "combined_finite_pulse_contrast",
    ), np.column_stack((times, markov, static, combined, 2 * ideal_prob - 1, finite_visibility)))
    return {
        "fringe_wait_ms": wait,
        "ideal_formula_max_error": float(np.max(np.abs(fringes[:, 2] - fringes[:, 3]))),
        "finite_vs_ideal_fringe_max_difference": float(np.max(np.abs(fringes[:, 2] - fringes[:, 4]))),
        "near_resonance_finite_vs_ideal_max_difference": float(np.max(
            np.abs(fringes[np.abs(fringes[:, 0]) <= sigma, 2] - fringes[np.abs(fringes[:, 0]) <= sigma, 4])
        )),
        "combined_gaussian_formula_max_error": float(np.max(np.abs(combined - (2 * ideal_prob - 1)))),
        "combined_finite_visibility_at_zero_wait": float(finite_visibility[0]),
    }


def _echo(output, times, offsets, weights, drive, t1, tphi, sigma):
    _, transverse = _rates(t1, tphi)
    markov = np.exp(-transverse * times)
    static = np.exp(-0.5 * (sigma * times)**2)
    static_echo = echo_bloch(offsets, times[:, None])[..., 1] @ weights
    markov_echo = echo_bloch(0.0, times, t1=t1, tphi=tphi)[..., 1]
    combined_echo = echo_bloch(offsets, times[:, None], t1=t1, tphi=tphi)[..., 1] @ weights
    finite_echo = echo_bloch(offsets, times[:, None], drive=drive, t1=t1, tphi=tphi)[..., 1] @ weights
    dense_offsets, dense_weights = gaussian_detunings(0, sigma, 64)
    refined_echo = (
        echo_bloch(dense_offsets, times[:, None], drive=drive, t1=t1, tphi=tphi)[..., 1] @ dense_weights
    )
    refined_fid = 2 * (
        ramsey_probability(dense_offsets, times[:, None], t1=t1, tphi=tphi) @ dense_weights
    ) - 1
    fid = markov * static
    errors = np.linspace(-0.4, 0.4, 41)
    times_map = np.linspace(times[0], times[-1], 121)
    pulse_error_map = np.array([
        echo_bloch(offsets, times_map[:, None], error, drive=drive, t1=t1, tphi=tphi)[..., 1] @ weights
        for error in errors
    ])
    _save_csv(output, "hahn_echo_envelopes", (
        "wait_ms", "static_fid", "static_ideal_echo", "markov_fid", "markov_ideal_echo", "combined_fid",
        "combined_ideal_echo", "combined_finite_echo",
    ), np.column_stack((times, static, static_echo, markov, markov_echo, fid, combined_echo, finite_echo)))
    x, y = np.meshgrid(times_map, errors, indexing="xy")
    _save_csv(output, "hahn_echo_errors", (
        "wait_ms", "fractional_refocusing_area_error", "echo_y",
    ), np.column_stack((x.ravel(), y.ravel(), pulse_error_map.ravel())))

    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10.3, 4.9), layout="constrained")
        envelope, pulse_error = figure.subplots(1, 2)
        envelope.plot(times, static, "-.", color=GREEN, label="Static-only FID")
        envelope.plot(times, static_echo, ":", color=GREEN, label="Static-only echo")
        envelope.plot(times, markov_echo, color=BLUE, label="Markovian FID or echo")
        envelope.plot(times, fid, "--", color=ORANGE, label="Combined FID")
        envelope.plot(times, finite_echo, ":", color=PURPLE, label="Combined echo, finite pulses")
        envelope.set(xlabel="Total free evolution (ms)", ylabel="Calibrated transverse signal",
                     title="Static refocusing and irreversible loss", ylim=(-.025, 1.025))
        envelope.grid(alpha=.2)
        envelope.legend(ncols=2, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.19))
        mesh = pulse_error.pcolormesh(times_map, 100 * errors, pulse_error_map,
                                      vmin=0, vmax=1, cmap="viridis", shading="auto",
                                      edgecolors="face", linewidth=.3)
        colorbar = figure.colorbar(mesh, ax=pulse_error, label=r"Echo signal $\langle Y\rangle$")
        colorbar.solids.set_rasterized(False)
        colorbar.solids.set_edgecolor("face")
        pulse_error.axhline(0, color="white", lw=.9, ls="--")
        pulse_error.set(xlabel="Total free evolution (ms)", ylabel="Refocusing pulse area error (%)",
                        title="Finite-pulse echo robustness")
        _save_figure(figure, output, "hahn_echo")

    point = int(np.argmin(np.abs(times - 8)))
    map_point = int(np.argmin(np.abs(times_map - 8)))
    return {
        "static_refocusing_max_error": float(np.max(np.abs(static_echo - 1))),
        "markov_echo_max_error": float(np.max(np.abs(markov_echo - markov))),
        "combined_echo_max_error": float(np.max(np.abs(combined_echo - markov))),
        "finite_echo_quadrature_refinement_max_change": float(np.max(np.abs(refined_echo - finite_echo))),
        "ideal_fid_quadrature_64_formula_max_error": float(np.max(np.abs(refined_fid - fid))),
        "example_wait_ms": float(times[point]),
        "example_combined_fid": float(fid[point]),
        "example_ideal_echo": float(combined_echo[point]),
        "example_finite_echo": float(finite_echo[point]),
        "example_echo_minus_20pct_area": float(pulse_error_map[10, map_point]),
        "example_echo_plus_20pct_area": float(pulse_error_map[30, map_point]),
    }


def run(output):
    output = Path(output)
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    drive, t1, tphi, sigma = 4., 60., 12., .45
    times = np.linspace(0, 12, 241)
    offsets, weights = gaussian_detunings(0, sigma)
    report = {
        "settings": {"drive_rad_per_ms": drive, "pi_over_2_pulse_ms": np.pi / (2 * drive),
                     "pi_pulse_ms": np.pi / drive, "t1_ms": t1, "tphi_ms": tphi,
                     "t2_ms": 1 / _rates(t1, tphi)[1], "sigma_delta_rad_per_ms": sigma,
                     "gaussian_t2_star_only_ms": np.sqrt(2) / sigma, "gauss_hermite_orders": [32, 64]},
        "ramsey": _ramsey(output, times, offsets, weights, drive, t1, tphi, sigma),
        "echo": _echo(output, times, offsets, weights, drive, t1, tphi, sigma),
    }
    (output / "sequences.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Ramsey and Hahn echo datasets written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
