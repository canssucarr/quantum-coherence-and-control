# Module A regression audit

The 31 existing tests passed before and after the optional-dependency change. The audit ran in the project's isolated Windows x64 environment with CPython 3.12.1, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest 9.2.0 and QuTiP 5.3.1. `pip check` found no broken requirements. The pinned versions are in [requirements-lock.txt](../requirements-lock.txt).

## Test and dependency results

Four tests formerly shared a fixture that always ran QuTiP. Only the independent solver comparison needs that solver. The trace, Hermiticity and positivity checks, the channel probability conservation test, and the full-versus-reduced calculation now use the NumPy/SciPy-only fixture. The QuTiP comparison retains its original cases and assertions and carries the `qutip` marker.

| Run on the original Module A tests | Passed | Failed | Skipped | Deselected |
| --- | ---: | ---: | ---: | ---: |
| Project environment with QuTiP | 31 | 0 | 0 | 0 |
| Dependency-free selection, `-m "not qutip"` | 30 | 0 | 0 | 1 |
| Independent QuTiP comparison, `-m qutip` | 1 | 0 | 0 | 30 |
| Simulated absence of QuTiP, all tests selected | 30 | 0 | 1 | 0 |

The missing-dependency run hid the installed module from that Python process. The marked test explicitly reported the missing dependency, while both full validation CLIs returned status 2 with installation guidance. An installed package that fails during import still produces an error and needs diagnosis. The full CLIs include QuTiP comparisons, so their results require that dependency.

For a full locked environment and standard test run, follow the [reproducibility guide](REPRODUCIBILITY.md). A minimal environment can use `python -m pip install -e ".[test]"` and run pytest with `-m "not qutip"`. To add the independent solver, install `python -m pip install -e ".[validation]"`. These extras use version ranges. The lock file selects the verified versions.

From the repository root, select only the existing Module A tests with:

```powershell
$moduleATests = @('tests/test_jaynes_cummings.py','tests/test_open_dynamics.py','tests/test_fidelity.py')
.\.venv\Scripts\python.exe -m pytest -q -rs @moduleATests
.\.venv\Scripts\python.exe -m pytest -q -m 'not qutip' @moduleATests
.\.venv\Scripts\python.exe -m pytest -q -m qutip @moduleATests
```

## Regeneration

All 24 original JSON, CSV and PNG files reproduced byte-for-byte. All eight PDFs matched after single-page rendering with Poppler at 96 dpi, allowing PDF metadata timestamps to differ. The original artifacts were preserved. The closed validation passed 11 of 11 checks and the open validation passed 9 of 9 checks. Regenerated validation JSON files still matched after the dependency changes. No machine-specific absolute path strings were found in the Module A repository material scanned, excluding the ignored local environment and trial files.

```powershell
$trial = 'results/trials/module-a-regression'
.\.venv\Scripts\python.exe -m qcc.atom_photon.validation --output "$trial/validation.json"
.\.venv\Scripts\python.exe -m qcc.atom_photon.experiment --output "$trial/atom_photon"
.\.venv\Scripts\python.exe -m qcc.atom_photon.open_validation --output "$trial/open_atom_photon/validation.json"
.\.venv\Scripts\python.exe -m qcc.atom_photon.open_experiment --output "$trial/open_atom_photon"
.\.venv\Scripts\python.exe -m qcc.atom_photon.open_regimes --output "$trial/open_atom_photon"
.\.venv\Scripts\python.exe -m qcc.atom_photon.fidelity --output "$trial/open_atom_photon"
```

The reported values were checked against the regenerated artifacts. They include the 6,296-point open-system sweep, the resonant finite-window extraction optimum near $\kappa/g_{\rm ref}=2.008$, and the balanced-loss unconditional Haar-mean fidelity of 0.890. [Open experiment summary](../results/open_atom_photon/summary.json) · [Fidelity summary](../results/open_atom_photon/fidelity_summary.json)

## Scope of the scientific claims

- Module A simulates a two-level emitter coupled to one cavity mode. Its dimensionless parameters describe an idealized system. A model calibrated to a ytterbium transition would need measured parameters and checks of the relevant level structure and motion.
- The intracavity photon occupation is an instantaneous probability within the model. The integrated cavity jump flux describes idealized cavity-channel release. Useful traveling photons additionally depend on the external port fraction, collection and detection efficiencies, and the selected temporal and spectral mode.
- Fidelity is to an intracavity vacuum–one-photon qubit at the stated readout time. The no-jump result assumes ideal monitoring and conditioning. Demonstrating a communication interface would require a defined traveling output mode and experimental characterization.
- The generated data are computational predictions. Published experimental observations cited in the [theory notes](THEORY.md) are separate evidence.
