"""Plot one result from each module using the archived numerical outputs."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render_summary(source, output):
    a = np.genfromtxt(source / "open_atom_photon/data/extraction_tradeoff.csv", delimiter=",", names=True)
    tradeoff = json.loads((source / "open_atom_photon/summary.json").read_text(encoding="utf-8"))["extraction_tradeoff"]
    b = np.genfromtxt(source / "collective/data/dark_release_traces.csv", delimiter=",", names=True)
    release = json.loads((source / "collective/release.json").read_text(encoding="utf-8"))
    c = load_rows(source / "spin_inference/data/finite_pulse_estimation.csv")
    spin = [row for row in c if float(row["true_field_ut"]) == 1.65 and int(row["total_shots"]) == 1800]
    regimes = list(dict.fromkeys(row["regime"] for row in spin))
    by_condition = {(row["regime"], row["case"]): row for row in spin}
    blue, orange, teal, ink = "#006ba4", "#c6570a", "#007b68", "#354757"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.15), layout="constrained")

    ax = axes[0]
    ax.plot(a["kappa_over_g_ref"], a["peak_p_cavity_photon"], color=blue, label="Peak cavity population")
    ax.plot(a["kappa_over_g_ref"], a["cavity_yield_at_window"], color=orange, ls="--", label=r"Cavity yield by $\tau=8$")
    for key, color in (("intracavity", blue), ("finite_window_yield", orange)):
        point = tradeoff[key]
        ax.scatter(point["kappa"], point["value"], color=color, zorder=3, clip_on=False)
    ax.set(title="A  Cavity transfer and extraction", xlabel=r"Cavity decay $\kappa/g_{\rm ref}$", ylabel="Probability", xlim=(0, 6), ylim=(0, 0.85))
    ax.legend(loc="upper right", fontsize=8, frameon=False)

    ax = axes[1]
    case = release["trace_case_ids"].index("Scheduled mixing")
    trace = b[b["case_id"] == case]
    start = release["trigger_tau"]
    stop = start + release["pulse_width_tau"]
    ax.axvspan(start, stop, color=blue, alpha=0.12, lw=0, label="Mismatch pulse")
    ax.plot(trace["tau"], trace["p_dark"], color=blue, label="Dark-state survival")
    ax.plot(trace["tau"], trace["i_collective"], color=teal, ls="--", label="Shared-channel yield")
    ax.set(title="B  Protect and release one excitation", xlabel=r"Time $\tau=\Gamma_{\rm ref}t$", ylabel="Probability", xlim=(0, 12), ylim=(0, 1.06))
    ax.legend(loc="lower right", fontsize=8, frameon=False)

    ax = axes[2]
    x = np.arange(len(regimes))
    ax.axhline(95, color=ink, lw=1.1, alpha=0.7, ls=":")
    for key, label, color, marker, offset in (
        ("A_ideal_ideal", "Ideal data, ideal fit", ink, "s", -0.16),
        ("B_finite_ideal", "Finite data, ideal fit", orange, "v", 0),
        ("C_finite_finite", "Finite data, finite fit", teal, "o", 0.16),
    ):
        selected = [by_condition[regime, key] for regime in regimes]
        estimate = np.array([float(row["lr95_coverage"]) for row in selected])
        lower = np.array([float(row["coverage_wilson_lower"]) for row in selected])
        upper = np.array([float(row["coverage_wilson_upper"]) for row in selected])
        error = np.maximum(0, np.vstack((estimate - lower, upper - estimate)))
        ax.errorbar(x + offset, 100 * estimate, yerr=100 * error, color=color, fmt=marker, capsize=2.5, label=label)
    regime_labels = {
        "Fast, small errors": "Fast, small\nerrors",
        "Finite, calibrated pulses": "Finite,\ncalibrated",
        "Finite, imperfect pulses": "Finite,\nimperfect",
    }
    ax.set_xticks(x, [regime_labels.get(regime, regime) for regime in regimes])
    ax.set(title="C  Ramsey inference at 1,800 shots", ylabel="Empirical 95% LR coverage (%)", ylim=(0, 105), xlim=(-0.4, len(regimes) - 0.6))
    ax.legend(loc="lower left", fontsize=8, frameon=True)

    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.title.set_fontweight("bold")
        ax.title.set_fontsize(10.4)
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"research_summary.{suffix}", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/portfolio"))
    args = parser.parse_args()
    render_summary(args.input, args.output)


if __name__ == "__main__":
    main()
