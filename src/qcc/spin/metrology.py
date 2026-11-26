"""Infer a proton-referenced magnetic-field offset from synthetic Ramsey counts."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure
from .model import PROTON_GAMMA


FIELD_BOUNDS = (-5.0, 5.0)
TRUE_FIELD = 1.65
SEED = 20261125
LR_CUTOFF = float(chi2.ppf(0.95, df=1))


@dataclass(frozen=True)
class RamseyDesign:
    """Ideal pulses and calibrated, exponentially damped binomial readout.

    Time is in ms, analyzer phase in radians, and field offset in µT.
    The final axis of probabilities holds the measurement settings.
    """

    times: np.ndarray
    phases: np.ndarray
    t2_ms: float
    readout_contrast: float = 0.94

    def __post_init__(self):
        times, phases = (np.asarray(a, dtype=float).copy() for a in (self.times, self.phases))
        if times.ndim != 1 or not times.size or times.shape != phases.shape:
            raise ValueError("time and phase must be matching nonempty one-dimensional arrays")
        if np.any(times < 0) or not np.all(np.isfinite(times)) or not np.all(np.isfinite(phases)):
            raise ValueError("times must be finite and nonnegative and phases must be finite")
        if not (self.t2_ms > 0 and 0 < self.readout_contrast <= 1):
            raise ValueError("T2 must be positive and readout contrast must be in (0, 1]")
        times.setflags(write=False)
        phases.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "phases", phases)

    @property
    def contrast(self):
        return self.readout_contrast * np.exp(-self.times / self.t2_ms)

    def _phase(self, field):
        return PROTON_GAMMA * np.asarray(field)[..., None] * self.times - self.phases

    def probability(self, field):
        return (1 + self.contrast * np.cos(self._phase(field))) / 2

    def fisher(self, field, shots):
        """Classical Fisher information for the specified binomial measurements."""
        probability = self.probability(field)
        gradient = -0.5 * self.contrast * PROTON_GAMMA * self.times * np.sin(self._phase(field))
        with np.errstate(divide="ignore", invalid="ignore"):
            regular = gradient**2 / (probability * (1 - probability))
        # Deterministic arms have a nonregular likelihood at this parameter.
        return np.sum(np.where(np.asarray(shots) == 0, 0.0, shots * regular), axis=-1)


def log_likelihood(count, shots, probability):
    """Binomial log likelihood without count-dependent combinatorial constants."""
    return np.sum(xlogy(count, probability) + xlog1py(shots - count, -probability), axis=-1)


def _grid_likelihood(counts, shots, probabilities):
    if np.any((probabilities == 0) | (probabilities == 1)):
        return np.stack([log_likelihood(row, shots, probabilities) for row in counts])
    return counts @ np.log(probabilities).T + (shots - counts) @ np.log1p(-probabilities).T


def _refined_peaks(grid, scores, evaluate):
    brackets = [(i - 1, i + 1) for i in find_peaks(scores)[0]]
    # A peak within the first or last cell can make the endpoint the best grid sample.
    if scores[0] >= scores[1]:
        brackets.append((0, 1))
    if scores[-1] >= scores[-2]:
        brackets.append((len(grid) - 2, len(grid) - 1))
    for left, right in brackets:
        fit = minimize_scalar(
            lambda field: -evaluate(field), method="bounded",
            bounds=(grid[left], grid[right]), options={"xatol": 1e-11},
        )
        if not fit.success:
            raise RuntimeError("could not refine a Ramsey likelihood extremum")
        yield fit.x, -fit.fun


def fit_fields(counts, shots, design, bounds=FIELD_BOUNDS, points=801):
    """Fit each row of counts by refining all sampled maxima and both boundaries."""
    counts = np.atleast_2d(np.asarray(counts, dtype=float))
    shots = np.broadcast_to(np.asarray(shots, dtype=float), (design.times.size,))
    if counts.shape[1] != shots.size or np.any(counts < 0) or np.any(counts > shots):
        raise ValueError("counts must match the design and lie between zero and the shot count")
    if not np.all(np.isfinite(counts)) or not np.all(np.isfinite(shots)):
        raise ValueError("counts and shot counts must be finite")
    if np.any(counts != np.floor(counts)) or np.any(shots != np.floor(shots)) or not np.any(shots):
        raise ValueError("binomial counts must be integers and the total shot count positive")
    if points < 3 or not np.all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("field bounds must increase and the search needs at least three grid points")
    grid = np.linspace(*bounds, points)
    scores = _grid_likelihood(counts, shots, design.probability(grid))
    estimates, maxima = np.empty(len(counts)), np.empty(len(counts))
    for index, (count, score) in enumerate(zip(counts, scores, strict=True)):
        def evaluate(field):
            return log_likelihood(count, shots, design.probability(field))

        candidates = [(grid[0], score[0]), (grid[-1], score[-1])]
        candidates.extend(_refined_peaks(grid, score, evaluate))
        estimates[index], maxima[index] = max(candidates, key=lambda peak: peak[1])
    return estimates, maxima


def synthetic_counts(design, field, shots, trials, rng):
    """Return independent synthetic excited-state counts for each measurement setting."""
    return rng.binomial(shots, design.probability(field), size=(trials, design.times.size))


def wilson(successes, attempts, z=1.959963984540054):
    """Wilson score interval for a binomial proportion."""
    probability = successes / attempts
    denominator = 1 + z**2 / attempts
    center = (probability + z**2 / (2 * attempts)) / denominator
    radius = z * np.sqrt((probability * (1 - probability) + z**2 / (4 * attempts)) / attempts)
    radius /= denominator
    lower = np.where(probability == 0, 0., center - radius)
    upper = np.where(probability == 1, 1., center + radius)
    if lower.ndim == 0:
        return lower.item(), upper.item()
    return lower, upper


def _lr_intervals(grid, scores, optimum, count, shots, design):
    """Refine the connected components of the plotted likelihood-ratio set."""
    threshold = optimum - LR_CUTOFF / 2

    def residual(field):
        return log_likelihood(count, shots, design.probability(field)) - threshold

    # An extremum inside a cell can cross the cutoff twice without changing
    # the signs at its endpoints. Insert these extrema before bracketing roots.
    values = scores - threshold
    extras = []
    for sign in (1, -1):
        for field, score in _refined_peaks(grid, sign * values, lambda b: sign * residual(b)):
            cell = np.searchsorted(grid, field) - 1
            if (grid[cell] < field < grid[cell + 1]
                    and ((values[cell:cell + 2] >= 0) != (sign * score >= 0)).all()):
                extras.append((field, sign * score))
    if extras:
        fields, new_values = np.array(extras).T
        order = np.argsort(np.concatenate((grid, fields)))
        grid = np.concatenate((grid, fields))[order]
        values = np.concatenate((values, new_values))[order]
    above = values >= 0
    roots = [brentq(residual, grid[i], grid[i + 1], xtol=1e-11)
             for i in np.flatnonzero(above[:-1] != above[1:])]
    if above[0]:
        roots.insert(0, float(grid[0]))
    if above[-1]:
        roots.append(float(grid[-1]))
    return [[left, right] for left, right in zip(roots[::2], roots[1::2], strict=True)]


def _example(output, design, trials, short_period):
    grid = np.linspace(*FIELD_BOUNDS, 2401)
    shots = 60
    count = synthetic_counts(design, TRUE_FIELD, shots, 1, np.random.default_rng([SEED, 1]))[0]
    one = RamseyDesign(design.times[-2:-1], design.phases[-2:-1], design.t2_ms)
    count_one = count[-2:-1]
    full = log_likelihood(count, shots, design.probability(grid))
    single = log_likelihood(count_one, shots, one.probability(grid))
    point, best = fit_fields(count, shots, design)
    _, single_best = fit_fields(count_one, shots, one)
    intervals = _lr_intervals(grid, full, best[0], count, shots, design)
    single_intervals = _lr_intervals(grid, single, single_best[0], count_one, shots, one)
    full_stat, one_stat = 2 * (best[0] - full), 2 * (single_best[0] - single)
    simple_period = 2 * np.pi / (PROTON_GAMMA * one.times[0])
    aliases = sorted({x for sign in (-1, 1) for winding in range(-4, 5)
                      if FIELD_BOUNDS[0] <= (x := winding * simple_period + sign * TRUE_FIELD)
                      <= FIELD_BOUNDS[1]})
    probabilities = design.probability(TRUE_FIELD)
    wilson_low, wilson_high = wilson(count, shots)
    _save_csv(output, "synthetic_ramsey", (
        "time_ms", "phase_rad", "field_offset_ut", "shots", "synthetic_excited_count",
        "true_probability", "observed_fraction", "wilson95_lower", "wilson95_upper",
    ), np.column_stack((
        design.times, design.phases, np.full(count.size, TRUE_FIELD), np.full(count.size, shots),
        count, probabilities, count / shots, wilson_low, wilson_high,
    )))
    _save_csv(output, "field_likelihood", (
        "field_offset_ut", "binomial_lr_statistic_single", "binomial_lr_statistic_all",
        "one_shot_fisher_single_per_ut2", "one_shot_per_setting_fisher_full_per_ut2",
    ), np.column_stack((grid, one_stat, full_stat, one.fisher(grid, 1), design.fisher(grid, 1))))
    figure = Figure(figsize=(10.6, 6.8), layout="constrained")
    (data_ax, likelihood_ax), (info_ax, fields_ax) = figure.subplots(2, 2)
    for phase, color, mark in ((0., BLUE, "o"), (np.pi / 2, ORANGE, "s")):
        use = design.phases == phase
        phase_label = "0" if phase == 0 else r"\pi/2"
        data_ax.plot(design.times[use], probabilities[use], color=color, alpha=.55)
        fraction = count[use] / shots
        data_ax.errorbar(design.times[use], fraction,
                         yerr=np.vstack((fraction - wilson_low[use], wilson_high[use] - fraction)),
                         color=color, fmt=mark, capsize=3, label=rf"$\varphi={phase_label}$")
    data_ax.set(title="Synthetic Ramsey measurements", xlabel="Interrogation time (ms)",
                ylabel="Excited-state fraction", ylim=(0, 1))
    data_ax.legend()
    likelihood_ax.plot(grid, one_stat, "--", color=ORANGE, label="5 ms, one phase")
    likelihood_ax.plot(grid, full_stat, color=BLUE, label="Three times, two phases")
    likelihood_ax.axhline(LR_CUTOFF, color="0.5", ls=":", label="95% LR cutoff")
    likelihood_ax.axvline(TRUE_FIELD, color="0.2", lw=.8, ls="--")
    likelihood_ax.set(title="Likelihood and periodic aliases", xlabel=r"Field offset ($\mu$T)",
                      ylabel=r"$2(\ell_{\max}-\ell)$", ylim=(0, 16))
    likelihood_ax.legend()
    info_ax.plot(grid, one.fisher(grid, 1), "--", color=ORANGE, label="5 ms, one phase")
    info_ax.plot(grid, design.fisher(grid, 1) / design.times.size,
                 color=BLUE, label="Three times, two phases")
    info_ax.axvline(TRUE_FIELD, color="0.2", lw=.8, ls="--")
    info_ax.set(title="Measurement choice affects information", xlabel=r"Field offset ($\mu$T)",
                ylabel=r"Fisher information per shot ($\mu$T$^{-2}$)")
    info_ax.legend()
    expected, inferred, stdev, biased, _ = trials.T
    fields_ax.plot(FIELD_BOUNDS, FIELD_BOUNDS, color="0.4", ls="--", label="True field")
    fields_ax.errorbar(expected, inferred, yerr=stdev, fmt="o", color=BLUE, capsize=3,
                       label="Matched, mean ± 1 SD")
    fields_ax.plot(expected, biased, ls="none", marker="x", color=ORANGE,
                   label="Fit ignores dephasing, mean")
    fields_ax.set(title="Reconstruction across synthetic fields", xlabel=r"True offset ($\mu$T)",
                  ylabel=r"Estimated offset ($\mu$T)")
    fields_ax.legend()
    for axis in (data_ax, likelihood_ax, info_ax, fields_ax):
        axis.grid(alpha=.2)
    _save_figure(figure, output, "ramsey_inference")
    return {
        "shots_per_setting": shots, "count": count.tolist(), "mle_ut": float(point[0]),
        "approx_lr95_regions_ut": intervals, "single_setting_lr95_regions_ut": single_intervals,
        "single_setting_exact_aliases_ut": aliases, "shortest_quadrature_period_ut": short_period,
    }


def _monte_carlo(output, design, ideal, shot_levels, replicates):
    estimation, detailed = [], []
    scenarios = (("matched", design, design), ("ideal_dephasing_free", ideal, ideal),
                 ("ignores_decoherence", design, ideal))
    for shots in shot_levels:
        noisy = synthetic_counts(design, TRUE_FIELD, shots, replicates, np.random.default_rng([SEED, 2, shots]))
        clean = synthetic_counts(ideal, TRUE_FIELD, shots, replicates, np.random.default_rng([SEED, 3, shots]))
        for case, (label, actual, fit_design) in enumerate(scenarios):
            counts = clean if case == 1 else noisy
            estimate, likelihood = fit_fields(counts, shots, fit_design)
            statistic = 2 * (
                likelihood - log_likelihood(counts, shots, fit_design.probability(TRUE_FIELD))
            )
            accepted = statistic <= LR_CUTOFF
            error = estimate - TRUE_FIELD
            stdev = float(np.std(estimate, ddof=1))
            coverage = float(np.mean(accepted))
            low, high = wilson(int(accepted.sum()), replicates)
            fisher_truth = float(actual.fisher(TRUE_FIELD, shots))
            estimation.append({
                "case": label, "total_shots": shots * design.times.size, "shots_per_setting": shots,
                "replicates": replicates, "mean_estimate_ut": float(np.mean(estimate)),
                "bias_ut": float(np.mean(error)), "bias_mc_se_ut": stdev / np.sqrt(replicates),
                "std_ut": stdev, "variance_ut2": stdev**2,
                "rmse_ut": float(np.sqrt(np.mean(error**2))),
                "crb_std_actual_ut": 1 / np.sqrt(fisher_truth),
                "fisher_actual_ut_inverse2": fisher_truth,
                "fisher_assumed_ut_inverse2": float(fit_design.fisher(TRUE_FIELD, shots)),
                "lr95_coverage": coverage, "coverage_mc_se": np.sqrt(coverage * (1-coverage) / replicates),
                "coverage_wilson_lower": low, "coverage_wilson_upper": high,
            })
            detailed.append(np.column_stack((
                np.full(replicates, case), np.full(replicates, shots),
                np.arange(replicates), counts, estimate, statistic, accepted,
            )))
    _save_csv(output, "field_trials", (
        "case_id", "shots_per_setting", "replicate", *(f"synthetic_count_arm_{i}" for i in range(design.times.size)),
        "estimate_ut", "lr_statistic_at_truth", "truth_in_lr95_set",
    ), np.vstack(detailed))
    columns = tuple(key for key in estimation[0] if key != "case")
    _save_csv(output, "field_estimation", ("case_id", *columns),
              np.array([[i % len(scenarios), *(row[key] for key in columns)]
                        for i, row in enumerate(estimation)]))

    figure = Figure(figsize=(11.0, 7.0), layout="constrained")
    (bias_ax, rmse_ax), (std_ax, coverage_ax) = figure.subplots(2, 2)
    for (label, _, _), color, name in zip(
        scenarios, (BLUE, "#007F65", ORANGE), ("Matched", "No dephasing", "Fit ignores dephasing"), strict=True
    ):
        rows = [row for row in estimation if row["case"] == label]
        shots = np.array([row["total_shots"] for row in rows])
        bias_ax.errorbar(shots, [row["bias_ut"] for row in rows],
                         yerr=[1.96 * row["bias_mc_se_ut"] for row in rows],
                         fmt="o-", color=color, capsize=3, label=name)
        rmse_ax.plot(shots, [row["rmse_ut"] for row in rows], "o-", color=color)
        std_ax.plot(shots, [row["std_ut"] for row in rows], "o-", color=color, label=name)
        if label != "ignores_decoherence":
            std_ax.plot(shots, [row["crb_std_actual_ut"] for row in rows], "--", color=color)
        coverage = np.array([row["lr95_coverage"] for row in rows])
        coverage_ax.errorbar(shots, coverage, yerr=np.vstack((
            coverage - [row["coverage_wilson_lower"] for row in rows],
            [row["coverage_wilson_upper"] for row in rows] - coverage,
        )), fmt="o-", color=color, capsize=3)
    bias_ax.axhline(0, ls=":", color=".4")
    coverage_ax.axhline(.95, ls=":", color=".4")
    bias_ax.legend()
    for axis, title, ylabel in (
        (bias_ax, "Estimator bias", r"Mean error ($\mu$T)"),
        (rmse_ax, "Estimation error", r"RMSE ($\mu$T)"),
        (std_ax, "Sampling precision and local Cramér–Rao bound", r"Standard deviation ($\mu$T)"),
        (coverage_ax, "Likelihood-ratio set coverage", "Coverage (Wilson 95% bars)"),
    ):
        axis.set(title=title, xscale="log", xlabel="Total shots over six settings", ylabel=ylabel)
        axis.grid(alpha=.2)
    std_ax.set_yscale("log")
    rmse_ax.set_yscale("log")
    coverage_ax.set_ylim(0, 1.04)
    _save_figure(figure, output, "metrology_monte_carlo")
    return estimation


def run(output, *, replicates=1000):
    """Run deterministic synthetic trials and write all numerical and figure outputs."""
    output = Path(output)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "data").mkdir(parents=True, exist_ok=True)
    times = np.repeat([1.2, 3., 5.], 2)
    phases = np.tile([0., np.pi / 2], 3)
    design = RamseyDesign(times, phases, 3.8)
    ideal = RamseyDesign(times, phases, np.inf)
    true_fields = np.array([-4., -2.8, -1.65, 0, 1.65, 2.8, 4.])
    recon = []
    for i, field in enumerate(true_fields):
        counts = synthetic_counts(design, field, 60, 256, np.random.default_rng([SEED, 4, i]))
        estimate, _ = fit_fields(counts, 60, design)
        biased, _ = fit_fields(counts, 60, ideal)
        recon.append([field, float(np.mean(estimate)), float(np.std(estimate, ddof=1)),
                      float(np.mean(biased)), float(np.std(biased, ddof=1))])
    recon = np.array(recon)
    _save_csv(output, "field_reconstruction", (
        "true_field_ut", "matched_mean_ut", "matched_std_ut",
        "ignores_decoherence_mean_ut", "ignores_decoherence_std_ut",
    ), recon)
    with mpl.rc_context(STYLE):
        example = _example(output, design, recon, 2 * np.pi / (PROTON_GAMMA * times[0]))
        rows = _monte_carlo(output, design, ideal, (12, 60, 300), replicates)
    sample = synthetic_counts(design, TRUE_FIELD, 60, 32, np.random.default_rng([SEED, 5]))
    coarse, _ = fit_fields(sample, 60, design)
    fine, _ = fit_fields(sample, 60, design, points=1601)
    probes = np.linspace(*FIELD_BOUNDS, 101)
    step = 1e-5
    slope_fd = (design.probability(probes + step) - design.probability(probes - step)) / (2 * step)
    probe_probability = design.probability(probes)
    fi_fd = np.sum(slope_fd**2 / (probe_probability * (1 - probe_probability)), axis=-1)
    summary = {
        "synthetic": True, "seed": SEED, "seed_key_tags": {
            "example": 1, "matched_trials": 2, "dephasing_free_trials": 3,
            "reconstruction": 4, "numerical_refinement": 5,
        },
        "generator": "NumPy default_rng PCG64; SeedSequence from integer keys",
        "field_definition": "B_ref - B_physical", "field_bounds_ut": list(FIELD_BOUNDS),
        "true_field_offset_ut": TRUE_FIELD, "proton_gamma_rad_per_ms_per_ut": PROTON_GAMMA,
        "times_ms": times.tolist(), "phases_rad": phases.tolist(),
        "matched_t2_ms": design.t2_ms, "readout_contrast": design.readout_contrast,
        "nominal_lr_coverage": .95, "lr_chi_square_cutoff": LR_CUTOFF,
        "field_reconstruction_replicates_per_point": 256,
        "field_reconstruction_max_abs_mean_errors_ut": {
            "matched": float(np.max(np.abs(recon[:, 1] - recon[:, 0]))),
            "ignores_decoherence": float(np.max(np.abs(recon[:, 3] - recon[:, 0]))),
        },
        "grid_refinement_max_estimate_change_ut": float(np.max(np.abs(fine - coarse))),
        "fisher_vs_finite_difference_max_abs_per_ut2": float(
            np.max(np.abs(design.fisher(probes, 1) - fi_fd))
        ),
        "example": example, "estimation": rows,
    }
    (output / "metrology_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    args = parser.parse_args()
    run(args.output)
    print(f"Synthetic metrology completed in {args.output}")


if __name__ == "__main__":
    main()
