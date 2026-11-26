"""Compare resonant damping poles with full Lindblad trajectories."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks

from qcc.core import evolve_lindblad, pure_density

from .model import JaynesCummings
from .open_model import asymptotic_cavity_yield, collapse_operators


def resonant_prediction(times, coupling, kappa, gamma):
    """Return photon probability, peak time, and signed pole discriminant."""
    r = (kappa + gamma) / 4
    discriminant = ((kappa - gamma) / 4)**2 - coupling**2
    if coupling == 0:
        # The photon population is identically zero, so the earliest peak is at zero.
        return np.zeros_like(times, dtype=float), 0.0, discriminant
    if discriminant < 0:
        omega = np.sqrt(-discriminant)
        kernel = np.exp(-r * times) * np.sin(omega * times) / omega
        peak = np.arctan2(omega, r) / omega
    elif discriminant > 0:
        s = np.sqrt(discriminant)
        kernel = np.exp((-r + s) * times) * (-np.expm1(-2 * s * times)) / (2 * s)
        peak = np.arctanh(s / r) / s
    else:
        kernel = times * np.exp(-r * times)
        peak = 1 / r
    return (coupling * kernel)**2, peak, discriminant


def run(output):
    coupling = 1.0
    times = np.linspace(0, 8, 1601)
    cases = (
        ("Oscillatory", 3.0, 3.0, "#0072B2"),
        ("Critical", 5.0, 1.0, "#6A3D9A"),
        ("Overdamped", 5.75, 0.25, "#D55E00"),
        ("Overdamped, rates exchanged", 0.25, 5.75, "#007F69"),
    )
    model = JaynesCummings(2, coupling, 0.0)
    initial = pure_density(model.ket(True, 0))
    rows, metrics = [], []
    with mpl.rc_context({"pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        figure = Figure(figsize=(9.0, 3.7), layout="constrained")
        trajectory, poles = figure.subplots(1, 2)
        for label, kappa, gamma, color in cases:
            density, emitted = evolve_lindblad(
                model.hamiltonian, initial, times, collapse_operators(model, kappa, gamma),
                rtol=1e-11, atol=1e-13,
                fluxes=(kappa * model.photon_number, gamma * model.atom_population),
            )
            photon = np.einsum("tij,ji->t", density, model.photon_number).real
            atom = np.einsum("tij,ji->t", density, model.atom_population).real
            exact, peak_time, disc = resonant_prediction(times, coupling, kappa, gamma)
            sample_peak = find_peaks(photon, prominence=1e-9)[0][0]
            interpolation = CubicSpline(times, photon)
            fitted_peak = minimize_scalar(
                lambda tau: -interpolation(tau), method="bounded",
                bounds=(times[sample_peak-1], times[sample_peak+1]), options={"xatol": 1e-12},
            )
            if not fitted_peak.success:
                raise RuntimeError("Could not resolve numerical transfer peak")
            rows.append(np.column_stack((
                times, np.full(times.shape, kappa), np.full(times.shape, gamma), atom, photon, exact,
                emitted[:, 0], emitted[:, 1],
            )))
            metrics.append({
                "label": label,
                "kappa": kappa,
                "gamma": gamma,
                "discriminant": float(disc),
                "photon_population_max_abs_error": float(np.max(np.abs(photon - exact))),
                "analytic_peak_tau": float(peak_time),
                "numerical_peak_tau": float(fitted_peak.x),
                "numerical_peak_population": float(-fitted_peak.fun),
                "pe_at_tau_1": float(atom[200]),
                "cavity_yield_at_time_stop": float(emitted[-1, 0]),
                "atom_yield_at_time_stop": float(emitted[-1, 1]),
                "asymptotic_cavity_yield": float(asymptotic_cavity_yield(coupling, 0, kappa, gamma)),
            })
            if kappa >= gamma:
                trajectory.plot(times, photon, color=color, lw=1.9, label=label)
                trajectory.plot(times[::80], exact[::80], "o", ms=3, mfc="none", mec=color)
        trajectory.set(xlim=(0, 3.5), xlabel=r"Dimensionless time $\tau$",
                       ylabel=r"Intracavity probability $P_c$", title="Photon population at fixed total loss")
        trajectory.legend(fontsize=9, frameon=False, loc="upper right")
        imbalance = np.linspace(0, 6, 601)
        split = np.sqrt((imbalance/4)**2 - coupling**2 + 0j)
        poles.plot(imbalance, split.real, label=r"$\operatorname{Re}(s)/g_{\rm ref}$",
                   color="#D55E00", lw=2)
        poles.plot(imbalance, split.imag, label=r"$\operatorname{Im}(s)/g_{\rm ref}$",
                   color="#0072B2", lw=2, ls="--")
        poles.axvline(4, color="0.4", lw=1, ls=":")
        poles.set(xlabel=r"Loss imbalance $|\kappa-\gamma|/g_{\rm ref}$",
                  ylabel="Half the pole separation", title="Resonant pole crossover",
                  xlim=(0, 6), ylim=(-0.035, 1.23))
        poles.legend(fontsize=9, frameon=False, loc="upper right")
        (output / "figures").mkdir(parents=True, exist_ok=True)
        for extension in ("png", "pdf"):
            figure.savefig(output / "figures" / f"resonant_regimes.{extension}", dpi=300)
    (output / "data").mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output / "data" / "resonant_regimes.csv", np.vstack(rows), delimiter=",", fmt="%.16g",
        header="tau,kappa_over_g_ref,gamma_over_g_ref,p_e,p_c_numeric,p_c_analytic,i_cavity,i_atom",
        comments="",
    )
    report = {"coupling_over_g_ref": coupling, "time_stop": float(times[-1]), "cases": metrics}
    (output / "regimes.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/open_atom_photon"))
    args = parser.parse_args()
    run(args.output)
    print(f"Resonant damping results written to {args.output}")


if __name__ == "__main__":
    main()
