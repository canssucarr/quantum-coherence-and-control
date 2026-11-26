"""Generate the closed Jaynes–Cummings baseline data and figures."""

import argparse
import json
import tomllib
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from qcc.core import evolve_spectral, expectation

from .model import JaynesCummings, analytic_transfer

BLUE = "#0072B2"
ORANGE = "#D55E00"
STYLE = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def _save_csv(output, name, columns, rows):
    np.savetxt(
        output / "data" / f"{name}.csv",
        rows,
        delimiter=",",
        header=",".join(columns),
        comments="",
        fmt="%.16g",
    )


def _save_figure(figure, output, name):
    folder = output / "figures"
    figure.savefig(folder / f"{name}.png", dpi=300)
    figure.savefig(folder / f"{name}.pdf")


def _grid(config, parameter):
    values = np.linspace(
        config[f"{parameter}_min"],
        config[f"{parameter}_max"],
        config[f"{parameter}_points"],
    )
    if values.size < 2 or not np.all(np.isfinite(values)) or np.any(np.diff(values) <= 0):
        raise ValueError(f"{parameter} grid requires at least two increasing finite values")
    return values


def _population_dynamics(config, levels, output):
    times = np.linspace(0, config["time_stop"], config["time_points"])
    coupling = config["coupling"]
    detunings = config["detunings"]
    if len(times) < 2 or times[-1] <= 0 or not detunings:
        raise ValueError("Population dynamics require a positive time interval and at least one detuning.")
    figure = Figure(figsize=(4.0 * len(detunings), 3.45), layout="constrained")
    axes = figure.subplots(1, len(detunings), sharey=True, squeeze=False)[0]
    rows, cases = [], []

    for axis, detuning in zip(axes, detunings, strict=True):
        model = JaynesCummings(levels=levels, coupling=coupling, detuning=detuning)
        initial = model.ket(excited=True, photons=0)
        states = evolve_spectral(model.hamiltonian, initial, times)
        excited = expectation(states, model.atom_population)
        # In the N=1 sector, photon number and one-photon probability coincide.
        photon = expectation(states, model.photon_number)
        analytic_photon = analytic_transfer(times, coupling, detuning)
        analytic_excited = 1.0 - analytic_photon
        first_peak = np.pi / np.hypot(detuning, 2 * coupling)
        at_peak = evolve_spectral(model.hamiltonian, initial, [first_peak])
        peak = expectation(at_peak, model.photon_number)[0]

        rows.append(np.column_stack((
            times, np.full(times.shape, coupling), np.full(times.shape, detuning),
            excited, photon, analytic_excited, analytic_photon,
        )))
        cases.append({
            "detuning": detuning,
            "analytic_first_peak_tau": float(first_peak),
            "analytic_peak_transfer": float(analytic_transfer([first_peak], coupling, detuning)[0]),
            "numerical_transfer_at_first_peak": float(peak),
            "max_abs_population_error": float(max(
                np.max(np.abs(excited - analytic_excited)),
                np.max(np.abs(photon - analytic_photon)),
            )),
            "max_abs_excitation_drift": float(np.max(np.abs(
                expectation(states, model.excitation) - 1
            ))),
        })

        axis.plot(times, excited, color=BLUE, lw=1.75)
        axis.plot(times, photon, "--", color=ORANGE, lw=1.75)
        marker_stride = max(1, len(times) // 16)
        marker_sampling = (marker_stride // 2, marker_stride)
        axis.plot(
            times, analytic_excited, "o", ms=3.6, mfc="white", mec=BLUE,
            markevery=marker_sampling,
        )
        axis.plot(
            times, analytic_photon, "o", ms=3.6, mfc="white", mec=ORANGE,
            markevery=marker_sampling,
        )
        label = "Resonant" if detuning == 0 else "Detuned"
        axis.set_title(rf"{label}  $\Delta/g_{{\mathrm{{ref}}}}={detuning:g}$")
        axis.set(xlim=(times[0], times[-1]), ylim=(-0.035, 1.035))
        axis.set_xlabel(r"Dimensionless time $\tau = g_{\mathrm{ref}}t$")
        axis.grid(alpha=0.2)

    axes[0].set_ylabel("Population")
    figure.suptitle(rf"Excitation exchange at $g/g_{{\mathrm{{ref}}}}={coupling:g}$")
    figure.legend(
        handles=[
            Line2D([], [], color=BLUE, label=r"Emitter excited, $P_e$"),
            Line2D([], [], color=ORANGE, linestyle="--", label=r"One photon, $P_1$"),
            Line2D([], [], linestyle="none", marker="o", ms=4, mfc="white",
                   color="0.3", label="Analytical prediction"),
        ],
        loc="outside lower center",
        ncols=3,
    )
    _save_figure(figure, output, "population_dynamics")
    _save_csv(output, "population_dynamics", (
        "tau", "g_over_g_ref", "detuning_over_g_ref", "p_e_numeric", "p_1_numeric",
        "p_e_analytic", "p_1_analytic",
    ), np.vstack(rows))
    return {"coupling": coupling, "cases": cases}


def _peak_transfer(config, levels, output):
    coupling = _grid(config, "coupling")
    detuning = _grid(config, "detuning")
    delta_grid, g_grid = np.meshgrid(detuning, coupling)
    omega = np.hypot(delta_grid, 2 * g_grid)
    first_peak = np.pi / omega
    analytic_peak = (2 * g_grid / omega) ** 2
    numeric_peak = np.empty_like(analytic_peak)

    for i, g in enumerate(coupling):
        for j, delta in enumerate(detuning):
            model = JaynesCummings(levels=levels, coupling=g, detuning=delta)
            state = evolve_spectral(
                model.hamiltonian, model.ket(excited=True, photons=0), [first_peak[i, j]]
            )
            numeric_peak[i, j] = expectation(state, model.photon_number)[0]

    figure = Figure(figsize=(6.6, 4.15), layout="constrained")
    axis = figure.subplots()
    mesh = axis.pcolormesh(
        detuning, coupling, numeric_peak, cmap="viridis", vmin=0, vmax=1, shading="auto",
        edgecolors="face", linewidth=0.5,
    )
    levels_in_range = [p for p in (0.5, 0.9) if numeric_peak.min() < p < numeric_peak.max()]
    if levels_in_range:
        contours = axis.contour(
            detuning, coupling, numeric_peak, levels=levels_in_range,
            colors=["white" if p == 0.5 else "black" for p in levels_in_range],
            linewidths=0.85,
        )
        axis.clabel(contours, fmt="%.1f", fontsize=9)
    axis.set(
        xlabel=r"Detuning $\Delta/g_{\mathrm{ref}}$",
        ylabel=r"Coupling $g/g_{\mathrm{ref}}$",
        title="Transfer at the predicted first maximum",
        xlim=(detuning[0], detuning[-1]),
        ylim=(coupling[0], coupling[-1]),
    )
    colorbar = figure.colorbar(mesh, ax=axis, label=r"One-photon probability $P_1$")
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    _save_figure(figure, output, "peak_transfer")
    _save_csv(output, "peak_transfer", (
        "detuning_over_g_ref", "g_over_g_ref", "first_peak_tau", "p_1_numeric", "p_1_analytic",
    ), np.column_stack((
        delta_grid.ravel(), g_grid.ravel(), first_peak.ravel(), numeric_peak.ravel(),
        analytic_peak.ravel(),
    )))
    return {
        "grid_points": int(numeric_peak.size),
        "max_abs_probability_error": float(np.max(np.abs(numeric_peak - analytic_peak))),
    }


def _one_excitation_eigenvalues(model):
    sector = np.column_stack((
        model.ket(excited=True, photons=0), model.ket(excited=False, photons=1)
    ))
    return np.linalg.eigvalsh(sector.conj().T @ model.hamiltonian @ sector)


def _dressed_energies(config, levels, output):
    detuning = _grid(config, "detuning")
    coupling = config["coupling"]
    numeric = np.stack([
        _one_excitation_eigenvalues(JaynesCummings(levels=levels, coupling=coupling, detuning=delta))
        for delta in detuning
    ])
    omega = np.hypot(detuning, 2 * coupling)
    analytic = np.column_stack(((detuning - omega) / 2, (detuning + omega) / 2))
    resonant_energies = _one_excitation_eigenvalues(
        JaynesCummings(levels=levels, coupling=coupling, detuning=0)
    )

    figure = Figure(figsize=(6.55, 4.35), layout="constrained")
    axis = figure.subplots()
    axis.plot(detuning, detuning, "--", color="0.45", lw=1.1, label="Bare energies")
    axis.axhline(0, ls="--", color="0.45", lw=1.1)
    axis.plot(detuning, numeric[:, 0], color=BLUE, lw=1.8, label=r"Lower dressed, $E_-$")
    axis.plot(detuning, numeric[:, 1], color=ORANGE, lw=1.8, label=r"Upper dressed, $E_+$")
    marker_stride = max(1, detuning.size // 13)
    for branch in range(2):
        axis.plot(
            detuning, analytic[:, branch], "o", ms=3.8, mfc="white", mec="0.25",
            markevery=(marker_stride // 2, marker_stride),
            label="Analytical prediction" if branch == 0 else None,
        )
    axis.set(
        xlabel=r"Detuning $\Delta/g_{\mathrm{ref}}$",
        ylabel=r"Rotating-frame energy $E/(\hbar g_{\mathrm{ref}})$",
        title=rf"One-excitation spectrum at $g/g_{{\mathrm{{ref}}}}={coupling:g}$",
        xlim=(detuning[0], detuning[-1]),
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="upper left")
    _save_figure(figure, output, "dressed_energies")
    _save_csv(output, "dressed_energies", (
        "detuning_over_g_ref", "g_over_g_ref", "e_minus_numeric", "e_plus_numeric",
        "e_minus_analytic", "e_plus_analytic",
    ), np.column_stack((detuning, np.full(detuning.shape, coupling), numeric, analytic)))
    return {
        "coupling": coupling,
        "numerical_resonant_gap": float(resonant_energies[1] - resonant_energies[0]),
        "analytic_resonant_gap": 2 * abs(coupling),
        "max_abs_energy_error": float(np.max(np.abs(numeric - analytic))),
    }


def run(config_file: Path, output: Path) -> dict:
    """Write a configuration snapshot, trajectories, scans, and both figure formats."""
    with config_file.open("rb") as stream:
        config = tomllib.load(stream)
    levels = config["model"]["levels"]
    if levels < 2:
        raise ValueError("The one-excitation studies require at least two Fock levels.")
    if config["sweep"]["coupling_min"] <= 0 or config["dynamics"]["coupling"] <= 0:
        raise ValueError("The first-peak studies require positive coupling.")
    for folder in ("data", "figures"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        summary = {
            "configuration": config,
            "dynamics": _population_dynamics(config["dynamics"], levels, output),
            "peak_transfer": _peak_transfer(config["sweep"], levels, output),
            "dressed_energies": _dressed_energies(config["energies"], levels, output),
        }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/jaynes_cummings.toml"))
    parser.add_argument("--output", type=Path, default=Path("results/atom_photon"))
    args = parser.parse_args()
    run(args.config, args.output)
    print(f"Jaynes–Cummings experiment written to {args.output}")


if __name__ == "__main__":
    main()
