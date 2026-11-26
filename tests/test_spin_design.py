import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from qcc.spin.design import clock_optimum, optimal_time, quadrature_information


@pytest.mark.parametrize("overhead", [None, 0., .4, 2., 6.])
def test_analytic_optima_match_numerical_search(overhead):
    def objective(t):
        return -quadrature_information(t, 6.) / (1 if overhead is None else t + overhead)

    optimum = minimize_scalar(objective, bounds=(.05, 20), method="bounded")
    assert optimum.success
    assert optimum.x == pytest.approx(optimal_time(6., overhead), abs=1e-5)


def test_integral_shot_allocation_satisfies_budget_and_dominates_grid():
    time, shots, total = clock_optimum(6., 2., 1200.)
    assert shots * (time + 2) <= 1200 + 1e-12
    grid = np.linspace(.05, 20, 2000)
    assert total >= np.max(np.floor(1200 / (grid + 2)) * quadrature_information(grid, 6.))
    assert optimal_time(np.inf, 2., limit=20.) == 20.
