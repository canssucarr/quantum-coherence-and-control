"""Compare ideal and finite-pulse field inference, including readout calibration."""

import argparse
import csv
import json
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.integrate import trapezoid
from scipy.optimize import minimize_scalar

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure
from qcc.core import evolve_lindblad, pure_density
from .metrology import LR_CUTOFF, RamseyDesign, _grid_likelihood, log_likelihood, wilson
from .model import GROUND, PROTON_GAMMA, spin_collapses, spin_hamiltonian
from .sequences import _free, _pulse_transfer


GREEN = "#007F65"
PURPLE = "#6A3D9A"
CASES = ("A_ideal_ideal", "B_finite_ideal", "C_finite_finite")
CALIBRATION_CASES = (
    "known", "wrong_contrast", "wrong_t2", "wrong_amplitude", "profile_contrast",
)


@dataclass(frozen=True)
class FiniteRamseyDesign:
    """Two fixed-duration rectangular pulses with dissipative Bloch evolution.

    Only the analyzer has a phase error. The pulse duration is set by the
    nominal drive, while the Hamiltonian uses the actual drive. A symmetric
    bit-flip readout maps population p to 1/2 + readout_contrast * (p - 1/2).
    """

    times: np.ndarray
    phases: np.ndarray
    t1_ms: float
    t2_ms: float
    nominal_drive: float
    amplitude_error: float
    phase_error_rad: float
    readout_contrast: float

    def __post_init__(self):
        ideal = RamseyDesign(self.times, self.phases, self.t2_ms, self.readout_contrast)
        if not 0 < self.t1_ms or self.t2_ms > 2 * self.t1_ms:
            raise ValueError("require positive T1 and 0 < T2 <= 2 T1")
        controls = (self.nominal_drive, self.amplitude_error, self.phase_error_rad)
        if not np.all(np.isfinite(controls)) or self.nominal_drive <= 0 or self.amplitude_error <= -1:
            raise ValueError("control parameters must be finite and drive amplitudes positive")
        object.__setattr__(self, "times", ideal.times)
        object.__setattr__(self, "phases", ideal.phases)

    @property
    def pulse_duration_ms(self):
        return np.pi / (2 * self.nominal_drive)

    @property
    def ideal(self):
        return RamseyDesign(self.times, self.phases, self.t2_ms, self.readout_contrast)

    def centered_population(self, field):
        """Return p_pop - 1/2 with the measurement setting on the final axis."""
        detuning = PROTON_GAMMA * np.asarray(field, dtype=float)
        rates = (1 / self.t1_ms, 1 / self.t2_ms)
        drive = self.nominal_drive * (1 + self.amplitude_error)
        transfer = _pulse_transfer(detuning, self.pulse_duration_ms, (drive, 0.0), rates)
        after_prep = transfer[..., :3, 2] + transfer[..., :3, 3]
        phase = self.phases + self.phase_error_rad
        # Rotate by -phase before using the same X pulse. The last rotation
        # back to the laboratory analyzer axes leaves the measured z unchanged.
        free = _free(after_prep[..., None, :], detuning[..., None], self.times, rates)
        x, y, z = np.moveaxis(free, -1, 0)
        ux, uy = np.cos(phase) * x + np.sin(phase) * y, -np.sin(phase) * x + np.cos(phase) * y
        zx, zy, zz, offset = np.moveaxis(transfer[..., None, 2, :], -1, 0)
        return -0.5 * (zx * ux + zy * uy + zz * z + offset)

    def probability(self, field):
        return 0.5 + self.readout_contrast * self.centered_population(field)


def _maximum(grid, scores):
    """Find the global sampled maximum and refine its smooth local peak."""
    rows = np.arange(scores.shape[0])
    # Flat profiles can have many exactly equivalent fits. Use the first point
    # within roundoff and do not refine there unless it has negative curvature.
    best = np.argmax(scores >= scores.max(axis=1, keepdims=True) - 1e-10, axis=1)
    anchor = np.clip(best, 1, grid.size - 2)
    center = scores[rows, anchor]
    left = scores[rows, anchor - 1] - center
    right = scores[rows, anchor + 1] - center
    curvature = left + right
    can_refine = curvature < -1e-10
    offset = (best - anchor).astype(float)
    offset[can_refine] = (left[can_refine] - right[can_refine]) / (2 * curvature[can_refine])
    # Constrain interpolation to the sampled peak's own cell and the search bounds.
    offset = np.clip(offset, np.maximum(best - anchor - .5, -anchor),
                     np.minimum(best - anchor + .5, grid.size - 1 - anchor))
    refined = center + (right - left) * offset / 2 + curvature * offset**2 / 2
    improves = refined > scores[rows, best]
    return (np.where(improves, grid[anchor] + (grid[1] - grid[0]) * offset, grid[best]),
            np.where(improves, refined, scores[rows, best]))


def _profile_contrast(counts, shots, centered, bounds):
    """Profile contrast at each field using its monotone likelihood score.

    The probability is affine in contrast. Bisection also finds a constrained
    endpoint maximum when the derivative retains one sign over the interval.
    """
    scores = np.empty((len(counts), len(centered)))
    for start in range(0, len(counts), 96):
        stop = start + 96
        count = counts[start:stop, None, :]
        shape = (len(count), len(centered), 1)
        low, high = np.full(shape, bounds[0]), np.full(shape, bounds[1])
        for _ in range(18):
            contrast = (low + high) / 2
            probability = 0.5 + contrast * centered
            positive = np.sum((count / probability - (shots - count) / (1 - probability)) * centered,
                              axis=-1, keepdims=True) > 0
            low = np.where(positive, contrast, low)
            high = np.where(positive, high, contrast)
        middle = (low + high) / 2
        # Evaluate both ends of the final bracket to include active boundaries.
        scores[start:stop] = np.maximum.reduce([
            log_likelihood(count, shots, 0.5 + contrast * centered)
            for contrast in (low, middle, high)
        ])
    return scores


def _stats(grid, scores, truth_scores, field):
    estimate, maximum = _maximum(grid, scores)
    error = estimate - field
    variance = float(np.var(estimate, ddof=1))
    statistic = 2 * (maximum - truth_scores)
    covered = statistic <= LR_CUTOFF
    coverage = float(np.mean(covered))
    low, high = wilson(int(covered.sum()), len(covered))
    return {
        "replicates": len(estimate),
        "bias_ut": float(np.mean(error)),
        "bias_mc_se_ut": float(np.sqrt(variance / len(estimate))),
        "std_ut": float(np.sqrt(variance)),
        "variance_ut2": variance,
        "rmse_ut": float(np.sqrt(np.mean(error**2))),
        "lr95_coverage": coverage,
        "coverage_mc_se": float(np.sqrt(coverage * (1 - coverage) / len(estimate))),
        "coverage_wilson_lower": float(low),
        "coverage_wilson_upper": float(high),
        "mle_at_field_bound_fraction": float(np.mean((estimate == grid[0]) | (estimate == grid[-1]))),
    }


def _write_rows(output, name, rows):
    keys = tuple(rows[0])
    with (output / "data" / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _make_design(config, times, regime):
    return FiniteRamseyDesign(
        np.repeat(times, 2), np.tile([0.0, np.pi / 2], len(times)), config["t1_ms"], config["t2_ms"],
        regime["nominal_drive_rad_per_ms"], regime["fractional_amplitude_error"],
        np.deg2rad(regime["analyzer_phase_error_deg"]), config["readout_contrast"],
    )


def _shot_count(design, total_shots):
    if total_shots <= 0 or total_shots % design.times.size:
        raise ValueError("total shots must be a positive multiple of the number of settings")
    return total_shots // design.times.size


def _expected_fit(grid, fit_probabilities, actual_probability):
    scores = log_likelihood(actual_probability, 1, fit_probabilities)[None, :]
    return _maximum(grid, scores)[0][0]


def _finite_pulse_study(config, grid, replicates):
    settings = config["finite_pulse"]
    rows, adequate, profiles, regimes = [], [], [], []
    refinement = {"max_mle_change_ut": 0.0, "max_lr_change": 0.0}
    for regime_index, regime in enumerate(settings["regimes"]):
        finite = _make_design(config, settings["times_ms"], regime)
        ideal = finite.ideal
        ideal_grid, finite_grid = ideal.probability(grid), finite.probability(grid)
        regimes.append({**regime, "per_pulse_duration_ms": finite.pulse_duration_ms})
        for field_index, field in enumerate(config["test_fields_ut"]):
            ideal_truth, finite_truth = ideal.probability(field), finite.probability(field)
            pseudo_true = float(_expected_fit(grid, ideal_grid, finite_truth))
            for total in settings["total_shots"]:
                shots = _shot_count(finite, total)
                ideal_rng = np.random.default_rng([config["seed"], 10, 0, field_index, total])
                finite_rng = np.random.default_rng([config["seed"], 10, 1, regime_index, field_index, total])
                ideal_counts = ideal_rng.binomial(shots, ideal_truth, size=(replicates, finite.times.size))
                finite_counts = finite_rng.binomial(shots, finite_truth, size=ideal_counts.shape)
                models = ((ideal_counts, ideal_grid, ideal_truth), (finite_counts, ideal_grid, ideal_truth),
                          (finite_counts, finite_grid, finite_truth))
                cases = {}
                for case, (counts, model_grid, model_truth) in zip(CASES, models, strict=True):
                    scores = _grid_likelihood(counts, shots, model_grid)
                    cases[case] = _stats(grid, scores,
                                         log_likelihood(counts, shots, model_truth), field)
                    if case == CASES[2] and field == config["reference_field_ut"]:
                        fine_grid = np.linspace(grid[0], grid[-1], 2 * grid.size - 1)
                        coarse = _maximum(grid, scores[:16])
                        fine = _maximum(fine_grid, _grid_likelihood(counts[:16], shots, finite.probability(fine_grid)))
                        refinement["max_mle_change_ut"] = max(refinement["max_mle_change_ut"],
                                                             float(np.max(np.abs(coarse[0] - fine[0]))))
                        refinement["max_lr_change"] = max(refinement["max_lr_change"],
                                                          float(2 * np.max(np.abs(coarse[1] - fine[1]))))
                    rows.append({"regime": regime["label"], "true_field_ut": field, "case": case,
                                 "total_shots": total, "shots_per_setting": shots,
                                 "allocated_clock_ms": float(total * (np.mean(finite.times)
                                     + 2 * finite.pulse_duration_ms + config["overhead_ms"])), **cases[case]})
                wrong, matched = cases[CASES[1]], cases[CASES[2]]
                bias_ratio = abs(pseudo_true - field) / matched["std_ut"]
                rmse_ratio = wrong["rmse_ut"] / matched["rmse_ut"]
                adequate.append({
                    "regime": regime["label"], "true_field_ut": field, "total_shots": total,
                    "pseudo_true_field_ut": pseudo_true, "pseudo_true_bias_ut": pseudo_true - field,
                    "abs_pseudo_true_bias_to_matched_sd": bias_ratio, "rmse_ratio": rmse_ratio,
                    "misspecified_coverage": wrong["lr95_coverage"],
                    "misspecified_coverage_wilson_lower": wrong["coverage_wilson_lower"],
                    "meets_criteria": (bias_ratio <= settings["max_bias_to_matched_sd"]
                                       and rmse_ratio <= settings["max_rmse_to_matched_rmse"]
                                       and wrong["coverage_wilson_lower"] >= settings["min_coverage_wilson_lower"]),
                })

            if field == config["reference_field_ut"]:
                shots = _shot_count(finite, settings["total_shots"][-1])
                for case, probability in ((CASES[1], ideal_grid), (CASES[2], finite_grid)):
                    score = log_likelihood(shots * finite_truth, shots, probability)[None, :]
                    _, maximum = _maximum(grid, score)
                    profiles.append((regime["label"], case, 2 * (maximum[0] - score[0])))
    return rows, adequate, profiles, regimes, refinement


def _identifiability(design, field):
    step = 1e-4
    probability = design.probability(field)
    probes = [(design.probability(field + step), design.probability(field - step))]
    for parameter in ("readout_contrast", "t2_ms", "amplitude_error"):
        base = getattr(design, parameter)
        probes.append(tuple(replace(design, **{parameter: base + direction * step}).probability(field)
                            for direction in (1, -1)))
    jacobian = np.column_stack([(up - down) / (2 * step) for up, down in probes])
    factor = np.sqrt(len(probability) * probability * (1 - probability))
    # Dimensionless local parameter increments: 1 µT, 0.10 unit contrast,
    # 1 ms in T2, 0.10 fractional amplitude. Conditioning depends on scaling.
    weighted = jacobian / factor[:, None] * [1., 0.1, 1., 0.1]
    values = np.linalg.svd(weighted[:, :2], compute_uv=False)
    fisher = weighted[:, :2].T @ weighted[:, :2]
    rank = int(np.linalg.matrix_rank(weighted[:, :2]))
    all_values = np.linalg.svd(weighted, compute_uv=False)
    return {
        "field_and_contrast_rank": rank,
        "field_and_contrast_scaled_jacobian_condition": float(values[0] / values[1]) if rank == 2 else None,
        "joint_all_four_rank": int(np.linalg.matrix_rank(weighted)),
        "joint_all_four_scaled_jacobian_singular_values": all_values.tolist(),
        "field_information_per_shot_known_contrast_ut_inverse2": float(fisher[0, 0]),
        "field_information_per_shot_profile_contrast_ut_inverse2": float(
            fisher[0, 0] - fisher[0, 1]**2 / fisher[1, 1]
        ) if rank == 2 else 0.0,
    }


def _reference_probability_error(design, fields):
    # Full complex density matrices and adaptive integration independently
    # check the affine propagator, covariance shortcut and readout mapping.
    pure_dephasing_rate = 1 / design.t2_ms - 0.5 / design.t1_ms
    jumps = spin_collapses(design.t1_ms, 1 / pure_dephasing_rate if pure_dephasing_rate else np.inf)
    drive = design.nominal_drive * (1 + design.amplitude_error)
    pulse = design.pulse_duration_ms
    reference = np.empty((len(fields), design.times.size))
    for i, field in enumerate(fields):
        for j, (wait, phase) in enumerate(zip(design.times, design.phases, strict=True)):
            density = pure_density(GROUND)
            for duration, amplitude, axis in ((pulse, drive, 0), (wait, 0, 0),
                                               (pulse, drive, phase + design.phase_error_rad)):
                hamiltonian = spin_hamiltonian(PROTON_GAMMA * field, amplitude, axis)
                if duration > 0:
                    evolution, _ = evolve_lindblad(hamiltonian, density, [duration], jumps, rtol=1e-12, atol=1e-14)
                    density = evolution[-1]
            reference[i, j] = .5 + design.readout_contrast * (density[1, 1].real - .5)
    return float(np.max(np.abs(reference - design.probability(fields))))


def _component_count(included):
    return np.sum(included[..., 1:] & ~included[..., :-1], axis=-1) + included[..., 0]


def _calibration_study(config, grid, replicates):
    settings = config["calibration"]
    regime = next(regime for regime in config["finite_pulse"]["regimes"]
                  if regime["label"] == settings["regime_label"])
    field = config["reference_field_ut"]
    bounds = settings["profile_contrast_bounds"]
    paired = _make_design(config, [settings["single_wait_ms"]], regime)
    one_phase = replace(paired, times=paired.times[:1], phases=paired.phases[:1])
    expanded = _make_design(config, settings["expanded_waits_ms"], regime)
    designs = (("one_time_one_phase", one_phase), ("one_time_two_phases", paired),
               ("two_times_two_phases", expanded))
    rows, profiles, identification = [], [], []
    refinement = {}
    for index, (design_label, design) in enumerate(designs):
        center, truth_center = design.centered_population(grid), design.centered_population(field)
        actual = design.probability(field)
        diagnosis = _identifiability(design, field)
        total = settings["total_shots"][-1]
        shots = _shot_count(design, total)
        expected = shots * actual[None, :]
        known_scores = _grid_likelihood(expected, shots, 0.5 + design.readout_contrast * center)
        profiled = _profile_contrast(expected, shots, center, bounds)
        known_deviance = 2 * (_maximum(grid, known_scores)[1][0] - known_scores[0])
        profile_deviance = 2 * (_maximum(grid, profiled)[1][0] - profiled[0])
        included = profile_deviance <= LR_CUTOFF
        diagnosis.update({"design": design_label, "times_ms": design.times.tolist(),
                          "phases_rad": design.phases.tolist(),
                          "expected_profile_grid_points_within_lr95": int(np.sum(included)),
                          "expected_profile_lr95_grid_component_count": int(_component_count(included))})
        identification.append(diagnosis)
        profiles.append((design_label, known_deviance, profile_deviance))
        # The sparse ridge is displayed and diagnosed but a single point
        # estimator there would depend on an arbitrary convention for tied maxima.
        if diagnosis["field_and_contrast_rank"] < 2:
            continue
        numerical = {"max_mle_change_ut": 0.0, "max_lr_change": 0.0,
                     "max_profile_score_error_vs_scalar_optimizer": 0.0}
        refinement[design_label] = numerical
        wrong_models = (design, replace(design, readout_contrast=settings["wrong_readout_contrast"]),
                        replace(design, t2_ms=settings["wrong_t2_ms"]),
                        replace(design, amplitude_error=settings["wrong_fractional_amplitude_error"]))
        model_grids = [model.probability(grid) for model in wrong_models]
        model_truths = [model.probability(field) for model in wrong_models]
        for total in settings["total_shots"]:
            shots = _shot_count(design, total)
            rng = np.random.default_rng([config["seed"], 11, index, total])
            counts = rng.binomial(shots, actual, size=(replicates, actual.size))
            fits = [(_grid_likelihood(counts, shots, probs), log_likelihood(counts, shots, at_truth))
                    for probs, at_truth in zip(model_grids, model_truths, strict=True)]
            fits.append((_profile_contrast(counts, shots, center, bounds),
                         _profile_contrast(counts, shots, truth_center[None, :], bounds)[:, 0]))
            for case, (score_grid, score_truth) in zip(CALIBRATION_CASES, fits, strict=True):
                _, maximum = _maximum(grid, score_grid)
                included = 2 * (maximum[:, None] - score_grid) <= LR_CUTOFF
                components = _component_count(included)
                widths = trapezoid(included.astype(float), x=grid, axis=-1)
                rows.append({"design": design_label, "case": case, "total_shots": total,
                             "shots_per_setting": shots,
                             "allocated_clock_ms": float(total * (np.mean(design.times)
                                 + 2 * design.pulse_duration_ms + config["overhead_ms"])),
                             "disconnected_lr95_set_fraction_on_grid": float(np.mean(components > 1)),
                             "mean_lr95_set_width_on_grid_ut": float(np.mean(widths)),
                             **_stats(grid, score_grid, score_truth, field)})

            # Numerical grid sensitivity is measured on the same observations.
            subset = counts[:16]
            refined_grid = np.linspace(grid[0], grid[-1], 2 * grid.size - 1)
            coarse = _maximum(grid, fits[-1][0][:len(subset)])
            fine = _maximum(refined_grid, _profile_contrast(
                subset, shots, design.centered_population(refined_grid), bounds,
            ))
            numerical["max_mle_change_ut"] = max(numerical["max_mle_change_ut"],
                                                  float(np.max(np.abs(coarse[0] - fine[0]))))
            numerical["max_lr_change"] = max(numerical["max_lr_change"],
                                             float(2 * np.max(np.abs(coarse[1] - fine[1]))))
            for count in subset[:4]:
                def objective(contrast):
                    return -log_likelihood(count, shots, 0.5 + contrast * truth_center)

                reference = minimize_scalar(objective, bounds=bounds, method="bounded",
                                            options={"xatol": 1e-12})
                expected_score = -min(reference.fun, objective(bounds[0]), objective(bounds[1]))
                score_at_truth = _profile_contrast(count[None, :], shots, truth_center[None, :], bounds)
                numerical["max_profile_score_error_vs_scalar_optimizer"] = max(
                    numerical["max_profile_score_error_vs_scalar_optimizer"],
                    abs(float(score_at_truth[0, 0]) - expected_score),
                )
    validation_error = _reference_probability_error(expanded, config["test_fields_ut"])
    return rows, identification, profiles, refinement, validation_error


def _coverage(ax, x, rows, color, *, label=None, linestyle="-"):
    y = np.array([row["lr95_coverage"] for row in rows])
    interval = np.array([[row["coverage_wilson_lower"], row["coverage_wilson_upper"]] for row in rows])
    ax.errorbar(x, y, yerr=np.maximum(0, np.vstack((y - interval[:, 0], interval[:, 1] - y))),
                fmt="o", ls=linestyle, color=color, capsize=3, label=label)


def _plot_finite(output, field, grid, rows, profiles, regimes):
    figure = Figure(figsize=(11.5, 6.7), layout="constrained")
    (bias, rmse), (coverage, likelihood) = figure.subplots(2, 2)
    for regime, color in zip(regimes, (GREEN, BLUE, ORANGE), strict=True):
        label = regime["label"]
        for case, style in ((CASES[1], "--"), (CASES[2], "-")):
            select = [row for row in rows if row["regime"] == label and row["case"] == case
                      and row["true_field_ut"] == field]
            shots = [row["total_shots"] for row in select]
            bias.errorbar(shots, [row["bias_ut"] for row in select],
                          yerr=[1.96 * row["bias_mc_se_ut"] for row in select],
                          fmt="o", ls=style, color=color, capsize=3, label=label if style == "--" else None)
            rmse.plot(shots, [row["rmse_ut"] for row in select], "o", ls=style, color=color)
            _coverage(coverage, shots, select, color, linestyle=style)
            score = next(values for name, scenario, values in profiles if name == label and scenario == case)
            likelihood.plot(grid, score, style, color=color)
    ideal = [row for row in rows if row["regime"] == regimes[0]["label"]
             and row["case"] == CASES[0] and row["true_field_ut"] == field]
    ideal_shots = [row["total_shots"] for row in ideal]
    bias.errorbar(ideal_shots, [row["bias_ut"] for row in ideal],
                  yerr=[1.96 * row["bias_mc_se_ut"] for row in ideal], color=".37", fmt="s:",
                  capsize=3, label="Ideal data, ideal model")
    rmse.plot(ideal_shots, [row["rmse_ut"] for row in ideal], "s:", color=".37")
    _coverage(coverage, ideal_shots, ideal, ".37", linestyle=":")
    for ax, title, ylabel in ((bias, "Field bias", r"Mean error ($\mu$T)"),
                              (rmse, "Total estimation error", r"RMSE ($\mu$T)"),
                              (coverage, "Likelihood-ratio coverage", "Coverage (Wilson 95% bars)")):
        ax.set(title=title, xlabel="Total shots", ylabel=ylabel, xscale="log")
        ax.set_xticks(ideal_shots, labels=[str(shots) for shots in ideal_shots])
    bias.axhline(0, ls=":", color=".55", lw=1)
    coverage.axhline(.95, ls=":", color=".55", lw=1)
    coverage.set_ylim(0, 1.04)
    likelihood.axhline(LR_CUTOFF, ls=":", color=".55", lw=1)
    likelihood.axvline(field, ls=":", color=".55", lw=1)
    likelihood.set(title=f"Expected likelihood, {ideal_shots[-1]} shots",
                   xlabel=r"Field offset ($\mu$T)", ylabel=r"$2(\ell_{\max}-\ell)$", ylim=(0, 18),
                   xlim=(field - 1.1, field + 1.1))
    handles, labels = bias.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=8)
    figure.suptitle(rf"Finite-pulse Ramsey inference at {field:g} $\mu$T" "\n"
                    "Solid lines use the finite model and dashed lines fit instantaneous pulses to finite data")
    for ax in (bias, rmse, coverage, likelihood):
        ax.grid(alpha=.2)
    _save_figure(figure, output, "finite_pulse_inference")


def _plot_calibration(output, grid, rows, profiles):
    figure = Figure(figsize=(10.9, 4.9), layout="constrained")
    profile_ax, coverage = figure.subplots(1, 2)
    for (_, known, profile), color, display in zip(
        profiles, (ORANGE, BLUE, GREEN), ("One time, one phase", "One time, two phases", "Two times, two phases"),
        strict=True,
    ):
        profile_ax.plot(grid, profile, color=color, label=display)
        profile_ax.plot(grid, known, color=color, ls="--", alpha=.75)
    profile_ax.axhline(LR_CUTOFF, color=".5", ls=":", lw=1)
    profile_ax.set(title="Expected likelihood over field", xlabel=r"Field offset ($\mu$T)",
                   ylabel=r"$2(\ell_{\max}-\ell)$", ylim=(0, 16))
    profile_ax.legend(fontsize=8)
    names = ("Known calibration", "Contrast too low", r"$T_2$ too long", "Amplitude error omitted", "Profiled contrast")
    colors = (BLUE, ORANGE, PURPLE, ".38", GREEN)
    lowest = 1.0
    for index, (name, key, color) in enumerate(zip(names, CALIBRATION_CASES, colors, strict=True)):
        chosen = [row for row in rows if row["design"] == "two_times_two_phases" and row["case"] == key]
        lowest = min(lowest, *(row["coverage_wilson_lower"] for row in chosen))
        totals = [row["total_shots"] for row in chosen]
        positions = np.arange(len(totals)) + .085 * (index - 2)
        _coverage(coverage, positions, chosen, color, label=name, linestyle="none")
    coverage.axhline(.95, color=".5", ls=":", lw=1)
    coverage.set_xticks(np.arange(len(totals)), labels=[str(total) for total in totals])
    coverage.set(title="Coverage with two times and two phases", xlabel="Total shots",
                 ylabel="Coverage (Wilson 95% bars)", ylim=(max(0, np.floor(lowest * 20) / 20 - .01), 1.01))
    coverage.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncols=2, fontsize=8)
    figure.suptitle("Readout contrast calibration in finite-pulse Ramsey inference\n"
                    f"Expected profiles use {totals[-1]:,} shots, with contrast profiled (solid) or fixed (dashed)")
    for axis in (profile_ax, coverage):
        axis.grid(alpha=.2)
    _save_figure(figure, output, "calibration_inference")


def run(output, config, *, quick=False):
    """Generate deterministic Monte Carlo summaries and likelihood figures."""
    output = Path(output)
    config = tomllib.loads(Path(config).read_text(encoding="utf-8"))
    for subdirectory in ("data", "figures"):
        (output / subdirectory).mkdir(parents=True, exist_ok=True)
    replicates = config["quick_replicates"] if quick else config["replicates"]
    if replicates < 2 or config["field_grid_points"] < 3:
        raise ValueError("at least two replicates and three field grid points are required")
    if config["reference_field_ut"] not in config["test_fields_ut"]:
        raise ValueError("the reference field must be included among test fields")
    low, high = config["field_bounds_ut"]
    if not np.isfinite([low, high]).all() or not low < high:
        raise ValueError("field bounds must be finite and increasing")
    if any(not low < field < high for field in config["test_fields_ut"]):
        raise ValueError("test fields must be strictly inside the field search bounds")
    grid = np.linspace(low, high, config["field_grid_points"])
    estimation, adequacy, finite_profiles, regimes, finite_refinement = _finite_pulse_study(config, grid, replicates)
    calibration, identification, calibration_profiles, calibration_refinement, physical_validation = _calibration_study(
        config, grid, replicates,
    )
    for name, rows in (("finite_pulse_estimation", estimation), ("ideal_pulse_adequacy", adequacy),
                       ("calibration_estimation", calibration)):
        _write_rows(output, name, rows)
    for name, regimes_or_designs, columns in (
        ("finite_pulse_profiles", finite_profiles, ("regime_id", "fit_case_id")),
        ("calibration_profiles", calibration_profiles, ("design_id", "fit_case_id")),
    ):
        if name == "finite_pulse_profiles":
            profiles = [(n // 2, n % 2, score) for n, (_, _, score) in enumerate(regimes_or_designs)]
        else:
            profiles = [(n, j, score) for n, (_, known, profiled) in enumerate(regimes_or_designs)
                        for j, score in enumerate((known, profiled))]
        _save_csv(output, name, (*columns, "field_offset_ut", "expected_lr_statistic"), np.vstack([
            np.column_stack((np.full(grid.size, index), np.full(grid.size, case), grid, profile))
            for index, case, profile in profiles
        ]))
    with mpl.rc_context(STYLE):
        _plot_finite(output, config["reference_field_ut"], grid, estimation, finite_profiles, regimes)
        _plot_calibration(output, grid, calibration, calibration_profiles)
    summary = {
        "synthetic_binomial_trials": True, "quick_mode": quick, "replicates_per_case": replicates,
        "settings": config, "gamma_proton_rad_per_ms_per_ut": PROTON_GAMMA,
        "generator": "NumPy PCG64 with SeedSequence integer keys",
        "seeds": {
            "C10_ideal": "seed, 10, 0, field index, total shots",
            "C10_finite": "seed, 10, 1, regime index, field index, total shots",
            "C11_finite": "seed, 11, design index, total shots",
        },
        "resource_convention": (
            "Each shot is allocated the free evolution time, two nominal physical pulse durations and a 2 ms "
            "preparation/readout overhead by default. The instantaneous-pulse control has idle padding after "
            "measurement to give the same fixed shot slots as the finite control within each regime. "
            "The calibration designs have equal mean waits by default."
        ),
        "coverage_convention": (
            "The asymptotic 95% likelihood-ratio set is intersected with the field search interval. "
            "Membership uses the likelihood at the exact truth and the approximate global maximum, so it "
            "includes disconnected components. The intervals on empirical coverage are binomial Wilson 95%. "
            "Profile likelihood uses one field restriction with the same constrained contrast nuisance "
            "in both maxima. Boundaries, aliasing and misspecification can invalidate nominal coverage."
        ),
        "model_scope": (
            "Fixed unknown field as a common detuning during pulses and waits, fixed calibration errors "
            "across repeated shots, Markovian T1 and T2, and symmetric readout error. "
            "No shot-to-shot detuning dispersion, drift or experimental calibration data are modeled."
        ),
        "max_abs_probability_error_vs_adaptive_density_integration": physical_validation,
        "finite_pulse": {"regimes": regimes, "estimation": estimation, "adequacy": adequacy,
                         "profile_fit_cases": [CASES[1], CASES[2]], "refinement": finite_refinement},
        "calibration": {"estimation": calibration, "identifiability": identification,
                        "aliased_point_estimates": (
                            "When several maxima yield practically identical likelihoods, a point estimate "
                            "can jump between them on grid refinement. Use the disconnected confidence set."
                        ),
                        "profile_fit_cases": ["known", "profile_contrast"], "refinement": calibration_refinement},
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/spin_inference.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/spin_inference"))
    parser.add_argument("--quick", action="store_true", help="use fewer Monte Carlo replicates for an execution check")
    args = parser.parse_args()
    run(args.output, args.config, quick=args.quick)
    print(f"Finite-pulse and calibration inference datasets written to {args.output}")


if __name__ == "__main__":
    main()
