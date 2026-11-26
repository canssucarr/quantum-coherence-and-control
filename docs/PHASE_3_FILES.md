# Phase 3 file inventory

## Modified

- `README.md`, `PROGRESS.md`, `pyproject.toml`
- `docs/REPORT.md`, `docs/REPRODUCIBILITY.md`, `docs/ROADMAP.md`
- `src/qcc/atom_photon/validation.py`, `src/qcc/atom_photon/open_validation.py`
- `tests/test_open_dynamics.py`

## New source, tests, configuration, and documents

- `src/qcc/collective/__init__.py`, `model.py`, `experiment.py`, `validation.py`, `robustness.py`, `dicke.py`, `summary.py` in the same directory
- `tests/test_collective.py`, `tests/test_collective_robustness.py`, `tests/test_dicke.py`
- `config/collective.toml`
- `docs/MODULE_A_AUDIT.md`, `docs/COLLECTIVE_THEORY.md`, `docs/PHASE_3_FILES.md`

## New generated deliverables

- `results/collective/baselines.json`, `dicke_summary.json`, `release.json`, `robustness.json`, `validation.json` in the same directory
- Under `results/collective/data/`
  - `two_emitter_baselines.csv`
  - `dark_leakage_rates.csv`, `dark_lifetimes.csv`, `dark_mechanisms.csv`, `dark_robustness_map.csv`
  - `dark_release_scan.csv`, `dark_release_traces.csv`
  - `dicke_metrics.csv`, `dicke_trajectories.csv`
- Under `results/collective/figures/`, each of these stems has a `.png` and a `.pdf`
  - `two_emitter_baselines`
  - `dark_mechanisms`, `dark_robustness`, `dark_release`
  - `dicke_emission`
  - `collective_summary`

Reproduction copies and figure-render checks live under ignored trial and environment paths. The Module A original outputs were preserved.
