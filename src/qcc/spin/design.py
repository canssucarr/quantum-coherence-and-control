"""Local Ramsey information under shot and clock-time budgets."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import minimize_scalar

from qcc.atom_photon.experiment import BLUE, ORANGE, STYLE, _save_csv, _save_figure

from .model import PROTON_GAMMA


def quadrature_information(time, coherence, contrast=.94):
    """Classical FI per binary shot at a known local quadrature, in µT^-2."""
    return (PROTON_GAMMA * contrast * time * np.exp(-time / coherence))**2


def optimal_time(coherence, overhead=None, *, limit=20.):
    """Continuous local optimum, capped by the declared interrogation window."""
    if np.isinf(coherence):
        return limit
    if overhead is None:
        optimum = coherence
    else:
        linear = coherence - 2 * overhead
        optimum = (linear + np.sqrt(linear**2 + 16*overhead*coherence)) / 4
    return min(optimum, limit)


def clock_optimum(coherence, overhead, budget, *, lower=.05, upper=20.):
    """Optimize exactly over possible integral shot allocations and their intervals."""
    shots = np.arange(1, int(np.floor(budget / (lower + overhead))) + 1)
    max_time = np.minimum(upper, budget / shots - overhead)
    feasible = max_time >= lower
    shots, max_time = shots[feasible], max_time[feasible]
    time = np.maximum(lower, np.minimum(max_time, coherence))
    information = shots * quadrature_information(time, coherence)
    index = np.argmax(information)
    return float(time[index]), int(shots[index]), float(information[index])


def run(output):
    limit, budget, count, overhead = 20., 1200., 200, 2.
    coherences = np.geomspace(.5, 64, 85)
    times = np.linspace(.05, limit, 400)
    scenarios = (("Fixed shots", None, BLUE), ("Clock, no overhead", 0., ORANGE),
                 ("Clock, 2 ms overhead", overhead, "#007F65"))
    curves, optimum_rows, cases = [], [], []
    max_optimizer_error = 0.
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        figure = Figure(figsize=(10.6, 4.25), layout="constrained")
        tradeoff, optimum_axis = figure.subplots(1, 2)
        for label, cost, color in scenarios:
            optimum_axis.plot(coherences, [optimal_time(c, cost) for c in coherences],
                              label=label, color=color)
            for coherence in (6., np.inf):
                scale = count if cost is None else budget / (times + cost)
                information = scale * quadrature_information(times, coherence)
                tradeoff.plot(times, information, color=color, ls=":" if np.isinf(coherence) else "-",
                              label=label if coherence == 6. else None)
                code = len(cases)
                curves.append(np.column_stack((np.full(times.size, code), times, information)))
                opt = optimal_time(coherence, cost)
                if cost is None:
                    t, shots = opt, count
                    total = shots * quadrature_information(t, coherence)
                else:
                    t, shots, total = clock_optimum(coherence, cost, budget)
                cases.append({
                    "strategy": label, "t2_ms": None if np.isinf(coherence) else coherence,
                    "continuous_optimum_ms": opt, "actual_optimum_ms": t, "shots": shots,
                    "fisher_uT_inverse_squared": float(total), "crb_std_uT": float(1/np.sqrt(total)),
                })
            for coherence in coherences:
                def negative_information(time):
                    value = quadrature_information(time, coherence)
                    return -value if cost is None else -value / (time + cost)
                result = minimize_scalar(negative_information, method="bounded",
                                         bounds=(.05, limit), options={"xatol": 1e-10})
                if not result.success:
                    raise RuntimeError(result.message)
                numerical = min((result.x, .05, limit), key=negative_information)
                exact = optimal_time(coherence, cost)
                max_optimizer_error = max(max_optimizer_error, abs(numerical-exact))
                optimum_rows.append((len(optimum_rows)//len(coherences), coherence, exact, numerical))
        tradeoff.set(title="Solid: 6 ms coherence   Dotted: ideal",
                     xlabel="Interrogation time (ms)", ylabel=r"Information per design ($\mu$T$^{-2}$)",
                     yscale="log")
        optimum_axis.set(title="Resource constraint changes the optimum", xscale="log", yscale="log",
                         xlabel=r"Coherence time $T_2$ (ms)", ylabel="Optimal interrogation (ms)")
        for axis in (tradeoff, optimum_axis):
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
        _save_figure(figure, output, "interrogation_design")
    _save_csv(output, "interrogation_curves", ("case_id", "time_ms", "total_information"), np.vstack(curves))
    _save_csv(output, "interrogation_optima", ("strategy_id", "t2_ms", "analytic_ms", "numerical_ms"),
              np.array(optimum_rows))
    report = {"clock_budget_ms": budget, "fixed_shots": count, "overhead_ms": overhead,
              "duration_cap_ms": limit, "minimum_duration_ms": .05, "contrast": .94,
              "max_numeric_optimum_disagreement_ms": float(max_optimizer_error), "cases": cases}
    (output / "interrogation_design.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if max_optimizer_error > 1e-5:
        raise RuntimeError("Numerical design optimum disagrees with the analytical prediction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/spin"))
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
