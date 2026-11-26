# Reproducibility

## Install and validate

Use CPython 3.12 from the repository root. The full dependency lock was tested on Windows x64 with Python 3.12.1. The runtime package requires NumPy, SciPy and Matplotlib. Pytest and QuTiP are included in the lock for independent validation. On another platform, select equivalent interpreter and library versions where wheels are available. The lock includes Windows-specific dependencies.

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-lock.txt
& $python -m pip install --no-deps --no-build-isolation .
& $python -m pip check
& $python -m pytest -ra
& $python -m pytest -m qutip -ra
```

On macOS or Linux, use `.venv/bin/python` in the equivalent commands. For development from editable source, append `-e` before the final `.` in the package install command. If PyPI certificate verification fails on a managed network, use the trusted CA bundle provided by the administrator with pip's `--cert` option. Python and the numerical commands use relative repository paths.

## Quick and full reproduction

```powershell
& $python -m qcc.reproduce --quick --output results/trials/quick
& $python -m qcc.reproduce --output results/trials/full --compare results
```

Quick mode runs four numerical validators and the finite-pulse inference workflow with 96 synthetic replicates per case. Its Monte Carlo results are suitable for verifying the workflow. Use the full 1,500-trial study for scientific comparisons. Full mode regenerates the complete scientific archive, builds the cross-module figure from regenerated data, and records timings in `reproduction_run.json`. Byte comparisons of numerical outputs and PNG figures are exact for the verified environment. Other BLAS or rendering libraries may give small discrepancies. The comparator also lists PDF pairs for rendered comparison because PDF metadata can vary by creation time.

To run studies individually, replace `<out>` with a fresh directory.

| Study | Python modules in order | Output argument |
| --- | --- | --- |
| Closed Jaynes–Cummings | `qcc.atom_photon.validation`, `qcc.atom_photon.experiment` | `--output <out>/validation.json` and `--output <out>/atom_photon` |
| Open Jaynes–Cummings | `qcc.atom_photon.open_validation`, `qcc.atom_photon.open_experiment`, `qcc.atom_photon.open_regimes`, `qcc.atom_photon.fidelity` | Validator uses `--output <out>/open_atom_photon/validation.json`. The others take `--output <out>/open_atom_photon`. |
| Collective emission | `qcc.collective.validation`, `qcc.collective.experiment`, `qcc.collective.robustness`, `qcc.collective.dicke`, `qcc.collective.summary` | `--output <out>/collective` |
| Spin control and metrology | `qcc.spin.validation`, `qcc.spin.control`, `qcc.spin.sequences`, `qcc.spin.metrology`, `qcc.spin.design`, `qcc.spin.summary` | `--output <out>/spin` |
| Finite-pulse inference | `qcc.spin.imperfect_inference` | `--output <out>/spin_inference` |
| Summary figure | `qcc.portfolio` | `--input <out> --output <out>/portfolio` |

The main A/B studies and C10/C11 load [TOML inputs](../config/). Supporting analyses record their scenario parameters in the code and the accompanying JSON. Module A times are in units of inverse reference angular coupling, Module B times in units of inverse reference decay rate, and Module C times in ms. Phase 4 spin metrology uses seed 20261125. C10/C11 use seed 20261126 with NumPy PCG64 and integer case keys. The [inference summary](../results/spin_inference/summary.json) records the seeds, design, budgets and diagnostics. Where finite-pulse data are fitted in two ways, both fitting paths use the same synthetic counts.

## Scientific archive

| Directory | Main records |
| --- | --- |
| [`results/atom_photon/`](../results/atom_photon) | Closed trajectories, transfer and dressed-energy scan, with separate [validation](../results/validation.json). |
| [`results/open_atom_photon/`](../results/open_atom_photon) | Loss maps, deadline optima, resonant regimes, cavity-qubit fidelity and open validation. |
| [`results/collective/`](../results/collective) | Two-emitter reference cases, robustness and leakage, release, Dicke ladders and QuTiP validation. |
| [`results/spin/`](../results/spin) | Control, Ramsey and echo, ideal-pulse estimation, interrogation optimization and QuTiP validation. |
| [`results/spin_inference/`](../results/spin_inference) | Finite and ideal comparisons, calibration sensitivity, profiles and adequacy data. |
| [`results/portfolio/`](../results/portfolio) | Three-panel PNG and vector PDF summary. |

The numerical validators record tolerances, residuals and configuration. For solver error interpretation and limitations, see the [physics audit](PHASE5_PHYSICS_AUDIT.md) and the [statistical audit](PHASE5_STATISTICS_AUDIT.md).

## Verification on 26 November 2026

| Check | Observed result |
| --- | --- |
| Original virtual environment, before changes | 91 collected, 91 passed, 0 failed, 0 skipped in 5.36 s. The separate QuTiP marker run passed 3 tests. |
| Fresh virtual environment and non-editable package installation | 100 collected, 100 passed, 0 failed, 0 skipped in 5.55 s. All 3 marked QuTiP tests passed separately in 3.25 s, with 97 deselected by that marker. |
| Full regeneration | 120.2 s. All 86 compared CSV, JSON and PNG outputs matched byte for byte. All 27 scientific PDF figures matched by rendered pixels at 120 dpi. |
| Quick regeneration | All four validators and the smaller inference workflow completed in 17.4 s. |

Full Phase 5 verification used Windows 11 x64, Python 3.12.1, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, QuTiP 5.3.1 and pytest 9.2.0. The clean test used a source-only copy of `src/`, `tests/`, `config/` and the packaging inputs. Public wheels matching the lock were downloaded to a scratch directory with a Windows trust bundle. Installation from the wheel directory was offline. The virtual environment did not use system site packages, `pip check` passed, and imports resolved to the clean environment's installed package.

| Validation comparison | Maximum observed absolute error |
| --- | ---: |
| Closed-system spectral populations vs analytical excitation-sector dynamics | `1.50e-15` |
| Closed-system QuTiP vs spectral atomic population | `5.73e-10` |
| Open atom–cavity QuTiP vs direct density-matrix element | `1.42e-11` |
| Open atom–cavity excitation and channel balance | `6.66e-16` |
| Two-emitter QuTiP vs direct density-matrix element | `2.75e-12` |
| Dicke ladder vs full-tensor flux for N = 2–4 | `1.15e-10` in units of the reference rate |
| Spin QuTiP vs direct density-matrix element | `1.04e-11` |
| Finite-pulse readout probability vs independently integrated density matrix | `4.86e-14` |

The open density-matrix minimum eigenvalue of `-3.57e-12` and minimum interpolated Dicke population of `-4.37e-12` remained within their declared physicality tolerances. The raw validation outputs retain these residuals. All earlier physics outputs and all existing field trials were preserved. Seven pre-existing spin archive files were regenerated to correct Wilson interval endpoints and error bars. Point estimates and empirical coverage were preserved. The [machine-readable test and reproduction record](../results/phase5_validation.json) provides individual test results and the compared files.

## Editable report and PDF rendering

The final author-edited report and brief are in [`output/pdf/`](../output/pdf). The renderer produces PDFs from the earlier [report](FINAL_REPORT.md) and [brief](RESEARCH_BRIEF.md) Markdown drafts. It overwrites the two PDF paths when run, so use a separate checkout to render the drafts. The renderer requires ReportLab 4.4.9, Matplotlib and Pillow.

```powershell
& $python -m pip install "reportlab==4.4.9"
& $python docs/build_portfolio_pdfs.py
```

The numerical run does not require ReportLab. A bundled ReportLab runtime without Matplotlib can build the documents using `--font-dir` pointing to an installed Matplotlib `mpl-data/fonts/ttf` directory. Poppler can render the final PDFs to PNG for layout review.
