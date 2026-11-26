"""Quantify transfer of an atomic qubit into the intracavity vacuum–photon qubit."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .experiment import BLUE, ORANGE, STYLE
from .open_model import sector_amplitudes


def transfer_metrics(excited_weight, atom_amplitude, photon_amplitude, *, compensate=True):
    """Return unconditional overlap, no-jump overlap, and no-jump probability.

    The target cavity ket has the same coefficients as the input atomic ket.
    The excited weight is |beta|^2. The amplitudes refer to a unit initial
    excitation and the zero-temperature model with two loss channels.
    For the conditional overlap, both channels are monitored perfectly.
    A no-jump event of probability zero has undefined conditional overlap.
    """
    weight = np.asarray(excited_weight, dtype=float)
    vacuum_weight = 1 - weight
    atom_population = abs(atom_amplitude) ** 2
    photon_population = abs(photon_amplitude) ** 2
    coherence = abs(photon_amplitude) if compensate else photon_amplitude.real
    no_jump_probability = vacuum_weight + weight * (atom_population + photon_population)
    cavity_photon = weight * photon_population
    cross_term = 2 * weight * vacuum_weight * coherence
    unconditional = vacuum_weight * (1 - cavity_photon) + weight * cavity_photon + cross_term
    conditional_numerator = (
        vacuum_weight * (vacuum_weight + weight * atom_population)
        + weight * cavity_photon
        + cross_term
    )
    conditional = np.divide(
        conditional_numerator,
        no_jump_probability,
        out=np.full(weight.shape, np.nan),
        where=no_jump_probability > 0,
    )
    return unconditional, conditional, no_jump_probability


def summarize_transfer(atom_amplitude, photon_amplitude):
    """Compute phase-corrected averages and infima over allowed pure inputs."""
    amplitude = abs(photon_amplitude)
    population = amplitude**2
    atomic_population = abs(atom_amplitude)**2
    survival = atomic_population + population
    average_success = (1 + survival) / 2
    unconditional_average = 0.5 + amplitude / 3 + population / 6
    # The Haar measure makes |beta|^2 uniform on [0, 1].
    # Integrate the unnormalized conditional overlap and divide by mean success.
    accepted_average = (unconditional_average - (1 - survival) / 6) / average_success

    # The derivative of the conditional overlap has sign
    # -(1-|Cc|)^2 + quadratic_coeff * (2p - (1-survival)*p^2).
    # It starts nonpositive and has at most one interior minimum.
    mismatch = (1 - amplitude)**2
    quadratic_coeff = mismatch - atomic_population
    worst_weight = 1.0
    if quadratic_coeff * (1 + survival) > mismatch:
        root_ratio = mismatch / quadratic_coeff
        worst_weight = root_ratio / (1 + np.sqrt(1 - (1 - survival) * root_ratio))
    # For zero survival the p=1 limit is zero, with the point itself undefined.
    worst_value = 0.0
    if survival > 0:
        worst_value = float(transfer_metrics(worst_weight, atom_amplitude, photon_amplitude)[1])
    return {
        "phase_correction_radians": float(-np.angle(photon_amplitude)),
        "photon_amplitude_magnitude": float(amplitude),
        "photon_population_for_excited_input": float(population),
        "unconditional_haar_average": float(unconditional_average),
        "unconditional_worst_case": float(population),
        "no_jump_accepted_haar_average": float(accepted_average),
        "no_jump_conditional_worst_case": worst_value,
        "no_jump_worst_fidelity_excited_weight": float(worst_weight),
        "no_jump_mean_success": float(average_success),
        "no_jump_minimum_success": float(survival),
    }


def run(output: Path):
    # Use exactly the same time optimizer and horizon convention as the population maps.
    from .open_experiment import peak_transfer

    horizon = 8.0
    cases = (
        ("Closed resonant", 1.0, 0.0, 0.0, 0.0),
        ("Balanced losses", 1.0, 0.0, 0.25, 0.25),
        ("Detuned, fast leakage", 1.0, 1.0, 3.0, 0.2),
    )
    weights = np.linspace(0, 1, 201)
    rows, summary = [], []
    colors = (BLUE, ORANGE, "#007D63", "0.44")
    styles = ("-", "--", "-.", ":")
    labels = ("Corrected unconditional", "Corrected no-jump",
              "No-jump probability", "Uncorrected unconditional")
    for directory in ("data", "figures"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10.25, 3.7), layout="constrained")
        axes = figure.subplots(1, len(cases), sharey=True)
        for index, (axis, (label, g, delta, kappa, gamma)) in enumerate(
            zip(axes, cases, strict=True)
        ):
            _, time = peak_transfer(horizon, g, delta, kappa, gamma)
            atom, photon = sector_amplitudes(time, g, delta, kappa, gamma)
            unconditional, conditional, success = transfer_metrics(weights, atom, photon)
            raw, _, _ = transfer_metrics(weights, atom, photon, compensate=False)
            rows.append(np.column_stack((
                np.full(weights.shape, index), weights, unconditional, conditional, success, raw,
            )))
            for series, color, style in zip(
                (unconditional, conditional, success, raw), colors, styles, strict=True
            ):
                axis.plot(weights, series, style, color=color, lw=1.8)
            axis.set(title=label, xlabel=r"Excited weight $|\beta|^2$",
                     xlim=(0, 1), ylim=(0, 1.045))
            axis.grid(alpha=0.2)
            summary.append({
                "case_index": index, "label": label,
                "g_over_g_ref": g, "detuning_over_g_ref": delta,
                "kappa_over_g_ref": kappa, "gamma_over_g_ref": gamma,
                "peak_time_tau": float(time),
                **summarize_transfer(atom, photon),
            })
        axes[0].set_ylabel("Fidelity or probability")
        figure.legend(
            [Line2D([], [], linestyle=style, color=color, lw=1.8)
             for style, color in zip(styles, colors, strict=True)],
            labels, loc="outside lower center", ncols=4,
        )
        figure.savefig(output / "figures" / "state_transfer_fidelity.png", dpi=300)
        figure.savefig(output / "figures" / "state_transfer_fidelity.pdf")
    np.savetxt(
        output / "data" / "state_transfer_fidelity.csv", np.vstack(rows), delimiter=",",
        header=("case_index,excited_weight,unconditional_fidelity,conditional_no_jump_fidelity,"
                "no_jump_probability,uncorrected_unconditional_fidelity"),
        comments="", fmt="%.16g",
    )
    result = {"window_tau": [0.0, horizon], "cases": summary}
    (output / "fidelity_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/open_atom_photon"))
    args = parser.parse_args()
    run(args.output)
    print(f"State-transfer fidelity written to {args.output}")


if __name__ == "__main__":
    main()
