"""Build the research summary figure from the generated Module B datasets."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_figure


def run(output):
    data = output / "data"
    baseline = np.genfromtxt(data / "two_emitter_baselines.csv", names=True, delimiter=",")
    rate = np.genfromtxt(data / "dark_leakage_rates.csv", names=True, delimiter=",")
    release = np.genfromtxt(data / "dark_release_traces.csv", names=True, delimiter=",")
    with (data / "dicke_metrics.csv").open(encoding="utf-8", newline="") as stream:
        dicke = [row for row in csv.DictReader(stream) if row["configuration"] == "fully_inverted"]
    release_settings = json.loads((output / "release.json").read_text(encoding="utf-8"))
    bath_settings = json.loads((output / "baselines.json").read_text(encoding="utf-8"))

    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10, 6.4), layout="constrained")
        (protection, leakage), (size, trigger) = figure.subplots(2, 2)
        for i, color, style in ((0, BLUE, "-"), (1, ORANGE, "--"), (3, "#007F65", ":")):
            rows = baseline[(baseline["bath_id"] == i) & (baseline["state_id"] == 1)]
            protection.plot(rows["tau"], rows["p_dark"], ls=style, color=color,
                            label=bath_settings["configuration"]["bath"][i]["name"])
        protection.set(title="Bath symmetry protects one excitation",
                       xlabel=r"Time $\tau$", ylabel=r"Dark-state survival $P_D$")
        protection.legend(loc="center right")

        delta = rate["mismatch_over_gamma_ref"]
        leakage.plot(delta, rate["exact_slow_rate"], color=BLUE, label="Exact population rate")
        leakage.plot(delta, rate["weak_rate"], "--", color=ORANGE, label=r"Weak estimate $\delta^2/\Gamma_B$")
        leakage.plot(delta[::5], rate["fitted_rate"][::5], "o", mfc="white", mec=BLUE, ms=4,
                     label="Numerical tail fit")
        leakage.set(title="Mismatch opens a quadratic leakage channel", xscale="log", yscale="log",
                    xlabel=r"Mismatch $\delta/\Gamma_{\rm ref}$", ylabel=r"Rate $/\Gamma_{\rm ref}$")
        leakage.legend()

        for channel, color, style in (("collective", ORANGE, "s--"), ("independent", BLUE, "o-")):
            rows = [row for row in dicke if row["channel"] == channel]
            size.plot([int(row["emitters"]) for row in rows], [float(row["peak_intensity"]) for row in rows],
                      style, color=color, label=channel.capitalize())
        size.set(title="Collective emission enhances the finite-ensemble peak",
                 xlabel="Emitter count", ylabel=r"Peak flux $I/\Gamma_{\rm ref}$")
        size.legend()

        onset, width = release_settings["trigger_tau"], release_settings["pulse_width_tau"]
        trigger.axvspan(onset, onset + width, color="0.92", label="Mismatch pulse")
        for label, color, style in (("Static", BLUE, ":"), ("Scheduled", ORANGE, "-")):
            case = next(i for i, name in enumerate(release_settings["trace_case_ids"]) if label in name)
            rows = release[release["case_id"] == case]
            trigger.plot(rows["tau"], rows["collective_flux"], style, color=color, label=label)
        trigger.set(title="A scheduled mismatch releases the stored excitation",
                    xlabel=r"Time $\tau$", ylabel=r"Collective flux $I/\Gamma_{\rm ref}$")
        trigger.legend()
        for axis in (protection, leakage, size, trigger):
            axis.grid(alpha=.2)
        _save_figure(figure, output, "collective_summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/collective"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
