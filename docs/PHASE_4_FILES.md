# Phase 4 file inventory

## Modified

- `README.md`, `PROGRESS.md`
- `docs/REPORT.md`, `docs/REPRODUCIBILITY.md`, `docs/ROADMAP.md`, `docs/COLLECTIVE_THEORY.md`
- `src/qcc/collective/experiment.py`

The collective benchmark now rejects settings outside the matching analytical model. The published waveguide paper attribution includes all four authors.

## Added

- `docs/SPIN_THEORY.md`, `docs/PHASE_4_FILES.md`
- Under `src/qcc/spin/` are `__init__.py`, `model.py`, `control.py`, `sequences.py`, `metrology.py`, `design.py`, `validation.py`, and `summary.py`.
- Under `tests/` are `test_spin_model.py`, `test_spin_control.py`, `test_spin_sequences.py`, `test_spin_metrology.py`, and `test_spin_design.py`.
- Under `results/spin/` are `control.json`, `sequences.json`, `metrology_summary.json`, `interrogation_design.json`, and `validation.json`.
- Under `results/spin/data/` are
  - `larmor.csv`, `larmor_field.csv`, `rabi.csv`, `pulse_maps.csv`, `pulse_phase.csv`, `spin_relaxation.csv`, `static_dispersion.csv`
  - `ramsey_fringes.csv`, `ramsey_visibility.csv`, `hahn_echo_envelopes.csv`, `hahn_echo_errors.csv`
  - `synthetic_ramsey.csv`, `field_likelihood.csv`, `field_trials.csv`, `field_estimation.csv`, `field_reconstruction.csv`
  - `interrogation_curves.csv`, `interrogation_optima.csv`
- Under `results/spin/figures/`, each of these stems has a `.png` and a `.pdf`
  - `spin_larmor`, `spin_rabi`, `pulse_robustness`, `spin_relaxation`
  - `ramsey_interferometry`, `hahn_echo`, `ramsey_inference`, `metrology_monte_carlo`
  - `interrogation_design`, `spin_summary`

Regeneration copies and rendered review previews are under ignored trial and environment paths.
