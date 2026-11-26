"""Build the Module C summary figure from the saved datasets."""

import argparse
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_figure


def run(output):
    def load(name):
        return np.genfromtxt(output / "data" / f"{name}.csv", names=True, delimiter=",")

    fringe = load("ramsey_fringes")
    echo = load("hahn_echo_envelopes")
    trials = load("field_estimation")
    optima = load("interrogation_optima")
    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10, 6.4), layout="constrained")
        (ax_phase, ax_echo), (ax_statistics, ax_design) = figure.subplots(2, 2)
        for phase, color, label in ((0., BLUE, r"$0$"), (np.pi/2, ORANGE, r"$\pi/2$")):
            data = fringe[np.isclose(fringe["phase_rad"], phase)]
            ax_phase.plot(data["detuning_rad_per_ms"], data["ideal_analytic_probability"],
                          color=color, label=label)
        ax_phase.set(title="Complementary Ramsey readouts", xlabel="Detuning (rad/ms)",
                     ylabel="Excited-state probability")
        ax_phase.legend(title="Readout phase")
        for column, label, ls, color in (
            ("combined_fid", "Free induction", ":", BLUE),
            ("combined_ideal_echo", "Ideal echo", "--", ORANGE),
            ("combined_finite_echo", "Finite-pulse echo", "-", "#007F65"),
        ):
            ax_echo.plot(echo["wait_ms"], echo[column], ls, color=color, label=label)
        ax_echo.set(title="Echo refocuses static spread", xlabel="Total free wait (ms)",
                    ylabel="Normalized signal")
        ax_echo.legend()
        # Matched generated and fitted model is the first case in the archived table.
        matched = trials[trials["case_id"] == 0]
        ax_statistics.loglog(matched["total_shots"], matched["rmse_ut"], "o-", color=BLUE,
                             label="Synthetic RMSE")
        ax_statistics.loglog(matched["total_shots"], matched["crb_std_actual_ut"], "s--",
                             color=ORANGE, label="Local CRB standard deviation")
        ax_statistics.set(title="Finite counts limit field estimation",
                          xlabel="Total shots", ylabel=r"Field error ($\mu$T)")
        ax_statistics.legend()
        for index, label, color in ((0, "Fixed shots", BLUE), (1, "Clock, no overhead", ORANGE),
                                    (2, "Clock, 2 ms overhead", "#007F65")):
            data = optima[optima["strategy_id"] == index]
            ax_design.loglog(data["t2_ms"], data["analytic_ms"], color=color, label=label)
        ax_design.set(title="The time budget changes the optimum", xlabel=r"$T_2$ (ms)",
                      ylabel="Optimal interrogation (ms)")
        ax_design.legend()
        for axis in figure.axes:
            axis.grid(alpha=.2)
        _save_figure(figure, output, "spin_summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
