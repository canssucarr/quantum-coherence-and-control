# Quantum Coherence and Control: Computational Studies of State Transfer, Collective Emission and Precision Measurement

My previous computational project, [Quantum Dynamics in One Dimension](https://github.com/canssucarr/quantum-dynamics-1d), studied the one-dimensional Schrödinger equation through bound states, tunnelling, wave-packet scattering and numerical convergence. Here I use numerical quantum mechanics to study interacting systems and ask how dissipation, symmetry and measurement constraints affect the outcome.

### Main findings

- **Atom–photon transfer.** Coherent coupling exchanges an excitation between an atom and a cavity. Detuning limits how much can transfer, and atomic decay competes with cavity emission. In the resonant case with `g/g_ref = 1` and `γ/g_ref = 0.4`, peak intracavity population is **0.744** at zero leakage. The probability of emission through the cavity channel by `τ = 8` peaks at **0.694** near `κ/g_ref = 2.008`. [Extraction data](results/open_atom_photon/summary.json)
- **Collective emission.** Destructive interference suppresses emission from a dark state. A timed frequency mismatch mixes it with a radiating state and releases **68.9%** of the stored excitation into the shared channel by `τ = 12`. Local decay at `0.06 Γ_ref` lowers that yield to **47.8%**. An excitation can also survive while its overlap with the original dark state decreases. The controlled-release calculation starts with one excitation. [Release data](results/collective/release.json) · [Dark-state robustness](results/collective/robustness.json)
- **Spin control and metrology.** Ramsey inference connects spin dynamics and statistical estimation, two parts of my Physics and Data Science studies. Decoherence reduces the readout contrast, and finite control pulses can shift the measurement probabilities. At a simulated offset of **1.65 µT** and **1,800 shots**, nominal 95% confidence sets covered the true field in **22.4%** of trials when **0.393 ms** pulses were treated as instantaneous. The finite-pulse fit to the same counts gave **95.1%** coverage. [Inference data](results/spin_inference/summary.json)

![Cavity transfer and extraction, controlled dark-state release, and Ramsey likelihood-ratio coverage](results/portfolio/research_summary.png)

[Research report](output/pdf/research-report.pdf) · [One-page research brief](output/pdf/research-brief.pdf) · [Markdown report draft](docs/FINAL_REPORT.md) · [Reproduction guide](docs/REPRODUCIBILITY.md)

The models use Hamiltonian, Lindblad and Bloch dynamics. Analytical limits, separate QuTiP models and seeded Ramsey simulations check the results. The cavity model uses one mode, the collective study treats idealized baths and ensembles of up to eight emitters, and the field estimates use synthetic counts. [Physics audit](docs/PHASE5_PHYSICS_AUDIT.md) · [Statistical audit](docs/PHASE5_STATISTICS_AUDIT.md)

### Run the project

From the repository root in PowerShell with Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation .
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m qcc.reproduce --quick --output results/trials/quick
```

For full regeneration, run `python -m qcc.reproduce --output results/trials/full --compare results` with the environment interpreter. The reproduction guide gives the commands for individual studies and explains the validation record. [Full workflow and file map](docs/REPRODUCIBILITY.md)

### Authorship

Cansu Uçar, second-year Physics and Data Science undergraduate at Constructor University Bremen. This independent computational physics project was developed with substantial assistance from AI coding tools, including ChatGPT and Codex, for research planning, implementation, testing and documentation. The findings come from simulations and analytical calculations.
