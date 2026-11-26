from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from qcc.core import evolve_lindblad, pure_density
from qcc.spin.imperfect_inference import FiniteRamseyDesign, _identifiability, _maximum, _profile_contrast
from qcc.spin.metrology import log_likelihood
from qcc.spin.model import GROUND, PROTON_GAMMA, spin_collapses, spin_hamiltonian


def _design():
    return FiniteRamseyDesign(
        [1.2, 1.2, 4.8, 4.8], [0, np.pi / 2, 0, np.pi / 2], 60, 3.8, 4., -.08, .14, .9,
    )


def test_finite_control_and_readout_against_density_matrix_segments():
    design = _design()
    fields = [-2.8, 0., 1.65]
    results = []
    actual_drive = design.nominal_drive * (1 + design.amplitude_error)
    jumps = spin_collapses(design.t1_ms, 1 / (1 / design.t2_ms - .5 / design.t1_ms))
    for field in fields:
        reference = []
        for time, phase in zip(design.times, design.phases, strict=True):
            state = pure_density(GROUND)
            for duration, drive, angle in ((design.pulse_duration_ms, actual_drive, 0.), (time, 0., 0.),
                                           (design.pulse_duration_ms, actual_drive, phase + design.phase_error_rad)):
                hamiltonian = spin_hamiltonian(PROTON_GAMMA * field, drive, angle)
                states, _ = evolve_lindblad(hamiltonian, state, [duration], jumps, rtol=1e-12, atol=1e-14)
                state = states[-1]
            reference.append(.5 + design.readout_contrast * (state[1, 1].real - .5))
        results.append(reference)
    np.testing.assert_allclose(design.probability(fields), results, atol=3e-12, rtol=0)


def test_amplitude_error_uses_fixed_duration_and_high_drive_recovers_ideal_pulses():
    design = replace(_design(), times=[2.], phases=[0.], t1_ms=np.inf, t2_ms=np.inf,
                     phase_error_rad=0., readout_contrast=1.)
    expected = np.sin(np.pi * (1 + design.amplitude_error) / 2)**2
    np.testing.assert_allclose(design.probability(0), [expected], atol=1e-15, rtol=0)
    fast = replace(_design(), nominal_drive=1e8, amplitude_error=0., phase_error_rad=0.)
    fields = np.linspace(-5, 5, 31)
    np.testing.assert_allclose(fast.probability(fields), fast.ideal.probability(fields), atol=4e-8, rtol=0)


def test_profile_matches_direct_scalar_optimizer_including_bounds():
    design = _design()
    center = design.centered_population([-4, 0, 1.65, 4])
    counts = np.array([[0, 0, 0, 0], [30, 30, 30, 30], [19, 25, 11, 20]])
    bounds = (.3, 1.)
    profiles = _profile_contrast(counts, 30, center, bounds)
    for i, count in enumerate(counts):
        for j, q in enumerate(center):
            def objective(contrast):
                return -log_likelihood(count, 30, .5 + contrast * q)

            result = minimize_scalar(objective, bounds=bounds, method="bounded")
            expected = -min(result.fun, objective(bounds[0]), objective(bounds[1]))
            np.testing.assert_allclose(profiles[i, j], expected, atol=5e-9, rtol=0)


def test_global_grid_interpolates_boundary_cells_and_keeps_the_tallest_mode():
    grid = np.linspace(-1, 1, 21)
    separated = np.maximum(-(grid + .55)**2 - .01, -(grid - .45)**2)
    scores = np.vstack((-(grid + .975)**2, -(grid - .975)**2, separated, -grid, np.ones_like(grid)))
    estimates, maxima = _maximum(grid, scores)
    np.testing.assert_allclose(estimates, [-.975, .975, .45, -1, -1], atol=1e-15, rtol=0)
    np.testing.assert_allclose(maxima, [0, 0, 0, 1, 1], atol=1e-15, rtol=0)


def test_identifiability_requires_complementary_settings():
    design = _design()
    sparse = replace(design, times=design.times[:1], phases=design.phases[:1])
    paired = replace(design, times=design.times[:2], phases=design.phases[:2])
    assert _identifiability(sparse, 1.65)["field_and_contrast_rank"] == 1
    assert _identifiability(paired, 1.65)["field_and_contrast_rank"] == 2
    assert _identifiability(paired, 1.65)["joint_all_four_rank"] == 2
    assert _identifiability(design, 1.65)["joint_all_four_rank"] == 4
