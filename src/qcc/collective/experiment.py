"""Compare bright, dark and localized preparations in four emitter baths."""

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure

from .model import BRIGHT, DARK, EG, N, N1, N2, evolve_two, observable, populations, two_emitters


def run(config_path, output):
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    times = np.linspace(0, config["window"]["duration"], config["window"]["points"])
    bath = config["bath"]
    rows, summary = [], []
    states = (("Bright", BRIGHT), ("Dark", DARK), ("Localized", EG))
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10, 6), layout="constrained")
        axes = figure.subplots(2, 2, sharex=True)
        for index, (style, color, case) in enumerate(zip(
            ("-", "--", "-.", ":"), (BLUE, ORANGE, "#007F65", "#6A3D9A"), bath, strict=True
        )):
            bath_name = case["name"]
            extra = case.keys() - {"name", "correlation", "independent"}
            if extra:
                raise ValueError(f"The analytical bath benchmark does not support {sorted(extra)}")
            parameters = {"correlation": case["correlation"], "independent": case["independent"]}
            _, _, rate_op = two_emitters(**parameters)
            gamma_b = 1 + parameters["correlation"] + parameters["independent"]
            gamma_d = 1 - parameters["correlation"] + parameters["independent"]
            for state_id, (state_name, ket) in enumerate(states):
                densities, counts = evolve_two(times, ket, **parameters)
                exc = observable(densities, N)
                flux = observable(densities, rate_op)
                bright, dark, ground = populations(densities).T
                coherence = densities[:, 2, 1]
                bd = np.einsum("i,tij,j->t", BRIGHT.conj(), densities, DARK)
                initial_pop = populations(np.outer(ket, ket.conj()))
                expected_bright = initial_pop[0] * np.exp(-gamma_b * times)
                expected_dark = initial_pop[1] * np.exp(-gamma_d * times)
                rows.append(np.column_stack((
                    np.full(times.size, index), np.full(times.size, state_id), times,
                    observable(densities, N1), observable(densities, N2), bright, dark, ground,
                    coherence.real, coherence.imag, bd.real, bd.imag, flux, counts, exc,
                    expected_bright, expected_dark,
                )))
                summary.append({
                    "bath": bath_name, "state": state_name, "bright_rate": gamma_b,
                    "dark_rate": gamma_d, "initial_flux": float(flux[0]),
                    "final_bright": float(bright[-1]), "final_dark": float(dark[-1]),
                    "final_emitted_count": float(counts[-1]),
                    "budget_error": float(np.max(np.abs(exc + counts - 1))),
                    "analytical_population_error": float(max(np.max(np.abs(bright-expected_bright)),
                                                              np.max(np.abs(dark-expected_dark)))),
                })
                if state_name == "Bright":
                    axes[0, 0].plot(times, flux, style, color=color, label=bath_name)
                elif state_name == "Dark":
                    axes[0, 1].plot(times, dark, style, color=color)
                else:
                    axes[1, 0].plot(times, exc, style, color=color)
                    axes[1, 1].plot(times, coherence.real, style, color=color)
        for axis, title, ylabel in zip(
            axes.flat, ("Bright preparation", "Dark preparation", "Localized excitation",
                        "Localized excitation"),
            (r"Total flux $I/\Gamma_{\rm ref}$", r"Survival $P_D$", r"Total excitation $\langle N_e\rangle$",
             r"Site coherence $\mathrm{Re}\,\rho_{eg,ge}$"), strict=True
        ):
            axis.set(title=title, ylabel=ylabel, xlim=(0, times[-1]))
            axis.grid(alpha=.2)
        for axis in axes[1]:
            axis.set_xlabel(r"Dimensionless time $\tau$")
        axes[0, 0].legend()
        _save_figure(figure, output, "two_emitter_baselines")
    _save_csv(output, "two_emitter_baselines", (
        "bath_id", "state_id", "tau", "p_site_1_excited", "p_site_2_excited", "p_bright",
        "p_dark", "p_gg", "site_coherence_real", "site_coherence_imag", "bd_coherence_real",
        "bd_coherence_imag", "total_flux_over_gamma_ref", "counts", "excitation",
        "p_bright_analytic", "p_dark_analytic",
    ), np.vstack(rows))
    (output / "baselines.json").write_text(
        json.dumps({"configuration": config, "rows": summary}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/collective.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/collective"))
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == "__main__":
    main()
