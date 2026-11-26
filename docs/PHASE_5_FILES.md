# Phase 5 file inventory

Compared with SHA-256 hashes of the pre-edit source, documentation, configuration, tests and scientific archive. The baseline was a local working tree before the first Git commit. Scratch validation runs, wheels, environments and caches are excluded.

## Updated files

- `.gitignore`
- `PROGRESS.md`
- `README.md`
- `docs/COLLECTIVE_THEORY.md`
- `docs/OPEN_THEORY.md`
- `docs/REPORT.md`
- `docs/REPRODUCIBILITY.md`
- `results/spin/data/field_estimation.csv`
- `results/spin/data/synthetic_ramsey.csv`
- `results/spin/figures/metrology_monte_carlo.pdf`
- `results/spin/figures/metrology_monte_carlo.png`
- `results/spin/figures/ramsey_inference.pdf`
- `results/spin/figures/ramsey_inference.png`
- `results/spin/metrology_summary.json`
- `src/qcc/atom_photon/open_regimes.py`
- `src/qcc/spin/metrology.py`
- `tests/test_open_dynamics.py`
- `tests/test_spin_metrology.py`

The seven updated pre-existing spin result files reflect the Wilson interval correction. The earlier field trials, estimates and empirical coverage remained unchanged. All pre-existing files in the baseline remain present.

## New files

- `config/spin_inference.toml`
- `docs/FINAL_REPORT.md`
- `docs/PHASE5_PHYSICS_AUDIT.md`
- `docs/PHASE5_STATISTICS_AUDIT.md`
- `docs/PHASE_5_FILES.md`
- `docs/RESEARCH_BRIEF.md`
- `docs/build_portfolio_pdfs.py`
- `output/pdf/research-brief.pdf`
- `output/pdf/research-report.pdf`
- `results/phase5_validation.json`
- `results/portfolio/research_summary.pdf`
- `results/portfolio/research_summary.png`
- `results/spin_inference/data/calibration_estimation.csv`
- `results/spin_inference/data/calibration_profiles.csv`
- `results/spin_inference/data/finite_pulse_estimation.csv`
- `results/spin_inference/data/finite_pulse_profiles.csv`
- `results/spin_inference/data/ideal_pulse_adequacy.csv`
- `results/spin_inference/figures/calibration_inference.pdf`
- `results/spin_inference/figures/calibration_inference.png`
- `results/spin_inference/figures/finite_pulse_inference.pdf`
- `results/spin_inference/figures/finite_pulse_inference.png`
- `results/spin_inference/summary.json`
- `src/qcc/portfolio.py`
- `src/qcc/reproduce.py`
- `src/qcc/spin/imperfect_inference.py`
- `tests/test_spin_imperfect_inference.py`
