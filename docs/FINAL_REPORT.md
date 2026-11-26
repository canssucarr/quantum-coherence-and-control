# Quantum Coherence and Control: Computational Studies of State Transfer, Collective Emission and Precision Measurement

**Cansu Uçar**  
Physics and Data Science at Constructor University Bremen  
Independent undergraduate computational project

## Abstract

This project uses analytical limits and numerical simulations to study state transfer, emission and measurement. In the atom–cavity model, the largest intracavity occupation is 0.744 at zero cavity leakage. The probability of emission through the cavity channel by the chosen deadline peaks at 0.694 with leakage. In the collective model, a timed frequency mismatch releases 0.689 of a stored excitation into a shared bath with ideal storage and 0.478 with local loss. In a Ramsey benchmark at 1.65 µT and 1,800 shots, nominal 95% confidence sets cover the simulated field in 22.4% of trials with an instantaneous-pulse fit and 95.1% with a finite-pulse fit to the same data.

## Motivation and research question

**How do coherent interactions, symmetry, environmental noise and operational constraints affect the transfer, preservation, manipulation and measurement of quantum information?**

In an earlier computational project, I studied the one-dimensional Schrödinger equation through bound states, tunnelling, wave-packet scattering and numerical convergence. This project extends that work to interacting and dissipative systems. It also connects two parts of my Physics and Data Science studies. The Ramsey model links the dynamics of a driven spin to a field estimate and lets me examine how assumptions about the measurement affect its uncertainty.

The atom–cavity study asks how coupling and loss affect photon emission by a deadline. The collective study asks how interference can protect an excitation and how a frequency mismatch can release it. The spin study asks how control and decoherence affect a magnetic-field estimate. Each uses a model simple enough to compare with analytical limits.

<!-- pagebreak -->

## 1. Shared theoretical framework

The Hamiltonian H generates coherent dynamics. A state vector suffices for an isolated pure state. A density matrix ρ describes mixed initial states, partial traces and states averaged over unobserved outcomes. For a Markovian reservoir with time-independent rates, we integrate the Lindblad equation [1].

> dρ/dt = −i[H/ℏ, ρ] + Σⱼ (LⱼρLⱼ† − ½{Lⱼ†Lⱼ, ρ}).                         (1)

The operators Lⱼ describe distinct environmental channels. An observable A has expectation Tr(Aρ). For a vacuum decay channel the expected jump flux is Tr(Lⱼ†Lⱼρ). Integrating the flux gives the expected count, which equals the probability of emission into that channel when the initial state supports at most one decay event. The trace of the dissipator in (1) vanishes by cyclicity. Valid rates preserve positivity in the exact evolution.

### Propagation and independent checks

Spectral propagation provides a reference for the closed Hamiltonian. Adaptive DOP853 integrates kets or density-matrix elements for the full tensor model. Matrix exponentials propagate low-dimensional time-independent blocks, and segment products treat switched controls. Reduced equations follow from explicit excitation or symmetry assumptions. Independent QuTiP models assemble operators from their own basis and use separate solvers. Tolerance refinements measure sensitivity to numerical settings in each implementation. Analytical limits and separate operator constructions catch errors shared by refinements.

### Conventions

Module A uses angular frequencies scaled by a positive reference coupling g<sub>ref</sub> and dimensionless time τ = g<sub>ref</sub>t. Module B divides rates by the reference site decay rate Γ<sub>ref</sub> and uses τ = Γ<sub>ref</sub>t. Module C uses time in ms, angular frequency in rad/ms and field offsets in µT. The two dimensionless times represent different physical scales.

<!-- pagebreak -->

## 2. Atom–photon transfer and extraction

In the cavity rotating frame, the Jaynes–Cummings model [2] has the one-excitation basis |e,0⟩ and |g,1⟩. The diagonal energies divided by ℏ are Δ and 0, where Δ = ω<sub>a</sub> − ω<sub>c</sub>. The off-diagonal entries are g, chosen real by a basis phase. Diagonalizing this block gives the oscillation rate Ω = √(Δ²+4g²) and the population for an initially excited atom and empty cavity.

> P<sub>c</sub>(t) = (4g²/Ω²) sin²(Ωt/2),       t<sub>peak</sub> = π/Ω for g ≠ 0.          (2)

On resonance, the closed model permits complete transfer. At Δ/g = 2 the maximum falls to one half even as the population oscillation speeds up. Decay acts through √κ a for cavity leakage and √γ σ₋ for atomic spontaneous emission. The squared no-jump amplitudes give the surviving atomic and cavity populations. Integrating each population weighted by its decay rate gives the probability of emission into that channel.

> Y<sub>κ</sub>(T) = ∫₀ᵀ κP<sub>c</sub>(t) dt,       P<sub>e</sub>(T) + P<sub>c</sub>(T) + Y<sub>κ</sub>(T) + Y<sub>γ</sub>(T) = 1.       (3)

At resonance, with g/g<sub>ref</sub> = 1 and γ/g<sub>ref</sub> = 0.4, the peak intracavity occupation is 0.744 at κ = 0, where the cavity yield is zero. The yield by τ = 8 reaches 0.69434 at κ/g<sub>ref</sub> = 2.0076, where the peak occupation is 0.227. The infinite-window optimum is κ = 2|g| with yield 0.69444. At τ = 1, the optimum moves to κ/g<sub>ref</sub> ≈ 3.92 and the yield falls to 0.275. Some leakage is needed for emission. At higher rates it also drains the cavity before the atom can transfer much population. A shorter deadline gives more weight to early emission and shifts this balance.

![Figure 1. Intracavity occupation and cavity-channel extraction for the resonant loss scan. Markers show the optima under each definition and deadline.](../results/open_atom_photon/figures/extraction_tradeoff.png)

Source: [Closed analytical and scan results](../results/atom_photon/summary.json) · [Open extraction predictions](../results/open_atom_photon/summary.json) · [Model derivations](OPEN_THEORY.md)

<!-- pagebreak -->

## 3. Collective emission and dark-state release

The ideal shared bath couples to J₋ = σ₋⁽¹⁾ + σ₋⁽²⁾. In the one-excitation sector, the normalized symmetric state |B⟩ radiates to |gg⟩ with a jump amplitude √2 in units of the one-site amplitude, whereas J₋|D⟩ = 0 for the antisymmetric state. The ideal bright population decays at 2Γ<sub>ref</sub>. A localized excitation has equal overlap probabilities with the two states and retains one half an excitation at long times. For correlated decay, the Hermitian rate matrix must be positive semidefinite. Its nonnegative eigenvalues and normalized eigenvectors define physical jumps for the chosen bath.

Opposite site frequency shifts of ±δ/2 couple |B⟩ and |D⟩ through the off-diagonal element δ/2. Eliminating the bright amplitude for weak mixing gives the slow dark-population decay rate

> Γ<sub>leak</sub> ≈ δ²/Γ<sub>B</sub>,        |δ| ≪ Γ<sub>B</sub>/2,        Γ<sub>B</sub> = 2Γ<sub>ref</sub>.                              (4)

The weak-mixing approximation stays within 5% on the sampled grid through δ/Γ<sub>ref</sub> = 0.423. For larger mismatch the approximation becomes less accurate. Local loss removes excitation directly, while dephasing changes interference and mixes the nominal bright and dark populations. Unequal couplings can rotate the protected state. The excitation can then survive in the one-excitation sector even as its overlap with the original antisymmetric state falls. The overlap can reach 1/e before the total excitation, and either observable may stay above that threshold for the whole observation window.

A rectangular mismatch δ/Γ<sub>ref</sub> = 1 acts from τ = 4 to 7. With ideal storage, shared-channel flux peaks at τ = 6 and the integrated yield reaches 0.68883 at τ = 12. A local rate of 0.06Γ<sub>ref</sub> leaves 0.78663 excitation just before the trigger and reduces the shared yield to 0.47824. In that lossy protocol, increasing δ/Γ<sub>ref</sub> from 1.85 to 2.50 raises peak flux from 0.404 to 0.539 in units of Γ<sub>ref</sub> while yield drops from 0.716 to 0.692. Each realization can emit at most one photon.

The separate Dicke study [3] uses the transition rate Γ<sub>ref</sub> k(N−k+1) for the symmetric state with k excitations. The full-inversion peak at N = 8 is 15.252Γ<sub>ref</sub> under collective decay, versus 8Γ<sub>ref</sub> for independent decay with the same site rate. Full tensor validation was run for N = 2–4. The N = 2–8 study is a finite-size result.

Source: [Robustness sweep](../results/collective/robustness.json) · [Scheduled release](../results/collective/release.json) · [Dicke ladder](../results/collective/dicke_summary.json) · [Derivations](COLLECTIVE_THEORY.md)

<!-- pagebreak -->

## 4. Spin control and measurement design

For a spin-½ in a drive rotating frame, H/ℏ = [ΔZ + Ω(cos φ X + sin φ Y)]/2. Here Δ is the drive minus the spin angular frequency, Ω is the Rabi angular frequency, and φ fixes the drive axis in the transverse plane. Ground-directed longitudinal decay with time T₁ and Markovian pure dephasing with time Tφ give 1/T₂ = 1/(2T₁) + 1/Tφ. Static frequency spread produces a distinct inhomogeneous decay envelope. Hahn echo reverses the accumulated static phase while Markovian coherence loss continues [4, 5].

An ideal Yπ pulse inverts the Z-basis population just as an Xπ pulse does, yet its average gate fidelity to Xπ is 1/3. The measurement of a single prepared input misses a rotation-axis error that matters for arbitrary inputs.

For ideal instantaneous Ramsey pulses and exponential dephasing, the probability of the excited readout outcome in an arm with free time t and analyzer phase φ is

> p(b;t,φ) = [1 + C exp(−t/T₂) cos(γₚbt − φ)]/2.                                       (5)

Here C is the symmetric readout contrast, b = B<sub>ref</sub> − B is the signed field offset and γ<sub>p</sub> = 0.26752 rad/(ms µT) is the proton angular gyromagnetic ratio. One cosine setting folds positive and negative phases and repeats modulo 2π. Combining phase quadratures and short and long waits helps distinguish fields within a declared acquisition interval.

At a locally calibrated quadrature, classical information per shot is proportional to t² exp(−2t/T₂). With a fixed clock budget and cycle overhead d, the continuous information rate includes a divisor t + d. At T₂ = 6 ms the optimal times in the illustrative model are 6 ms at fixed shots, 3 ms at fixed clock time with zero overhead, and 4 ms with 2 ms overhead. A genuinely unknown field requires phase and carrier calibration, a preliminary estimate or an adaptive design to operate near quadrature. The local optimum can coexist with global aliases.

Source: [Larmor, Rabi and gate benchmarks](../results/spin/control.json) · [Ramsey and echo](../results/spin/sequences.json) · [Interrogation optima](../results/spin/interrogation_design.json) · [Spin theory](SPIN_THEORY.md)

<!-- pagebreak -->

## 5. Finite-pulse magnetic-field inference

Each readout arm returns a synthetic binomial count Kⱼ out of nⱼ independent shots. For parameters θ the log likelihood, up to a data-only term, is

> ℓ(θ) = Σⱼ [Kⱼ log pⱼ(θ) + (nⱼ − Kⱼ) log(1 − pⱼ(θ))].                              (6)

The mean estimator error quantifies bias and the sample variance quantifies repeat-to-repeat spread. RMSE measures the root mean square of errors about the true simulated field. Empirical coverage is the proportion of simulated data sets whose full likelihood-ratio confidence set contains that field. The nominal 95% cutoff is asymptotic [6]. Wilson intervals on coverage quantify how well the simulations estimate the coverage itself.

The finite-pulse model uses the dissipative Bloch equation for two rectangular pulses and the free wait. Detuning acts during the pulses as well as during free evolution, changing the predicted readout probabilities. The simulations also vary pulse amplitude and analyzer phase errors and include longitudinal relaxation, transverse decoherence and imperfect contrast. The instantaneous fit keeps the free-evolution decoherence and calibrated readout contrast. Both fits to finite-pulse data use the same draws, so differences in coverage can be traced to the likelihood model.

### C10 results

Each case uses 1,500 trials, with 72, 360 or 1,800 shots across three waits and two readout phases. The working adequacy criterion requires an absolute expected-count fit shift of at most 0.25 matched standard deviations, at most 10% excess RMSE and a Wilson lower coverage bound of at least 92%. It is a study-specific criterion. At b = 1.65 µT, fast pulses of 0.065 ms with small calibration errors pass at 360 shots and fail at 1,800. The same fast regime passes all tested budgets at zero offset.

For calibrated 0.393 ms pulses at b = 1.65 µT and 1,800 shots, the ideal fit is biased by +0.328 µT with an RMSE of 0.352 µT and 22.4% coverage. The finite-pulse fit gives −0.009 µT bias, 0.106 µT RMSE and 95.1% coverage. The coverage intervals are 20.4–24.6% and 93.9–96.1%, respectively. At that field the imperfect slow pulses happen to yield smaller net bias than the calibrated slow pulses when both are fit with the ideal model. The joint amplitude and phase perturbations partly offset the bias in that condition. Four of 27 conditions met all adequacy criteria.

Source: [Finite-pulse configuration](../config/spin_inference.toml) · [Monte Carlo statistics](../results/spin_inference/data/finite_pulse_estimation.csv) · [Adequacy criteria and results](../results/spin_inference/summary.json)

<!-- pagebreak -->

## 6. Calibration uncertainty and global inference

This comparison changes the assumed readout contrast, T₂ or pulse amplitude while keeping the finite-pulse forward model. A calibration error can shift the best-fitting field and change the width of the likelihood peak. Additional shots can make that peak narrower while a systematic shift persists. In the ideal model an arm's local information is nⱼ(∂pⱼ/∂b)²/[pⱼ(1−pⱼ)]. This is classical Fisher information for the specified measurement. Comparison with the Cramér–Rao bound requires a regular, locally unbiased estimator under the data model. RMSE and coverage address different properties of an estimator, so both are reported.

### C11 results

A joint field and contrast profile is compared with known and deliberately wrong fixed calibration. One arm supplies one probability and supports a continuum of field–contrast pairs in ordinary interior cases. The local field–contrast sensitivity ranks were 1 with one arm and 2 with both two-phase designs. A design using two phases at one time still has global aliases. Two complementary phases at each of two waits reduce those aliases at the same shot count and mean wait. At 1,800 shots, known-calibration RMSE falls from about 2.00 µT to 0.105 µT, and the fraction of disconnected contrast-profile confidence sets drops from 71.1% to zero on the reported grid.

With two waits and two phases, empirical coverage at 1,800 shots is 96.1% with known calibration, 97.9% with fixed contrast 0.72 in place of 0.90, 93.7% with T₂ fixed at 4.75 ms in place of 3.8 ms, and 93.3% when the assumed pulse amplitude omits an 8% error. The contrast profile gives 96.0% coverage with an RMSE near 0.105 µT. The wrong-contrast fit overcovers in this example, while the amplitude error shifts the mean by +0.052 µT. The direction of the coverage change depends on the error and the design.

The project only profiles one nuisance in the selected calibrated finite-pulse design. Pulse amplitude and T₂ are assessed through fixed sensitivity shifts. The spread between repeated draws represents measurement statistics. Errors caused by systematically wrong calibration or idealized dynamics persist at fixed truth across repetitions. Numerical exponential and grid errors are checked independently. The profile results assume known pulse timing and phase and independent shots.

Source: [Calibration estimates and identifiability](../results/spin_inference/summary.json) · [Calibrated ideal-pulse benchmark](../results/spin/metrology_summary.json) · [Statistical audit](PHASE5_STATISTICS_AUDIT.md)

<!-- pagebreak -->

## 7. Cross-module results and numerical validation

![Figure 2. Panel A compares cavity population and finite-window emission. Panel B shows dark overlap and shared yield for the scheduled mismatch with ideal storage. Panel C shows Wilson intervals for the empirical coverage at b = 1.65 µT. Each panel uses its own physical units and operational metric.](../results/portfolio/research_summary.png)

The three studies show why the quantity used to judge a simulation matters. Closing the cavity helps build up population, but that population cannot leave through the cavity channel. In the collective model a dark excitation survives because it is decoupled from the shared bath, and the frequency mismatch opens a route for emission. In the spin model a smaller confidence set can still cover the true field less often when the likelihood neglects the dynamics during a pulse.

### Validation

The maximum QuTiP differences in the audited cases were 5.73 × 10⁻¹⁰ in the closed-system atomic population, 1.42 × 10⁻¹¹ in elements of the lossy atom–cavity density matrix, 2.75 × 10⁻¹² in the two-emitter density matrix and 1.04 × 10⁻¹¹ in the spin density matrix. The worst open atom–cavity eigenvalue was −3.57 × 10⁻¹², within the 5 × 10⁻¹¹ physicality tolerance. Small negative values are retained in the validation records. In the full-tensor Dicke benchmark the largest flux difference was 1.15 × 10⁻¹⁰Γ<sub>ref</sub>.

Analytical limits test excitation conservation, closed and decoupled dynamics, critical damping, dark-state protection and spin precession. Finite-pulse probabilities agree with independent density-matrix integration within 4.86 × 10⁻¹⁴. An independent likelihood fit changes field estimates by at most 4.12 × 10⁻⁵ µT on 1,152 tested fit comparisons and preserves every coverage decision in that sample. The clean installation passed all 100 tests and reproduced the 86 CSV, JSON and PNG files and all 27 scientific figure renders.

Sources: [Closed](../results/validation.json) · [Open](../results/open_atom_photon/validation.json) · [Collective](../results/collective/validation.json) · [Spin](../results/spin/validation.json) · [Reproduction and test records](REPRODUCIBILITY.md)

<!-- pagebreak -->

## 8. Limits, conclusions and reproducibility

**Atom–cavity scope.** The idealized two-level emitter and single mode omit ytterbium structure and device-specific loss, collection and detection. A useful collection port is a fraction of the cavity loss, and a propagating photonic qubit needs a specified temporal mode and coherence model. The project computes intracavity vacuum–one-photon fidelity after tracing out the atom. Conditional fidelity assumes perfect monitoring of both decay channels and is accompanied by a success probability. For balanced loss at 0.25g, phase-corrected unconditional mean fidelity is 0.890. The mean fidelity weighted by accepted no-jump events is 0.990 at mean success 0.848. [Fidelity data](../results/open_atom_photon/fidelity_summary.json)

**Collective scope.** The model uses prescribed real Markovian decay matrices. Coherent inter-emitter exchange and propagation are beyond its scope. The controlled protocol can emit at most one photon from the stored excitation. A study of cascades would require additional excitations and observables. The symmetric Dicke model at N ≤ 8 provides a separate comparison across small ensembles.

**Spin and statistical scope.** Synthetic binomial readout on a polarized two-level spin omits ensemble detection, drift and shot correlations. Reported operating regions depend on the tested field interval, pulses, calibration errors and resource budgets. Profile likelihood can lose coverage near constraints or under additional misspecification. The simulations supply no experimental sensitivity or evidence of quantum advantage.

**Conclusions.** The models show why the target observable and resource constraint must be specified before optimizing. Cavity loss can enable cavity-channel emission while reducing instantaneous occupation. A timed perturbation couples a protected excitation to a desired loss channel. Spin metrology requires both a coherent phase measurement and an observation model that supports reliable uncertainty.

**Reproduction.** From the repository root, install the pinned dependencies and local package in Python 3.12. Use the environment interpreter to run `python -m pytest -ra` and `python -m qcc.reproduce --output results/trials/full --compare results`. The reproduction guide records the clean install and describes the archived results.

**Acknowledgment.** This independent undergraduate project was developed with substantial assistance from AI coding tools, including ChatGPT and Codex, for implementation, testing and documentation. The findings come from simulations and analytical calculations.

Sources: [Installation and output guide](REPRODUCIBILITY.md) · [Project source](../src/qcc) · [Parameter configurations](../config)

<!-- pagebreak -->

## References

[1] G. Lindblad (1976). On the Generators of Quantum Dynamical Semigroups. *Communications in Mathematical Physics* 48, 119–130. [DOI](https://doi.org/10.1007/BF01608499)

[2] E. T. Jaynes and F. W. Cummings (1963). Comparison of Quantum and Semiclassical Radiation Theories with Application to the Beam Maser. *Proceedings of the IEEE* 51, 89–109. [DOI](https://doi.org/10.1109/PROC.1963.1664)

[3] R. H. Dicke (1954). Coherence in Spontaneous Radiation Processes. *Physical Review* 93, 99–110. [DOI](https://doi.org/10.1103/PhysRev.93.99)

[4] N. F. Ramsey (1950). A Molecular Beam Resonance Method with Separated Oscillating Fields. *Physical Review* 78, 695–699. [DOI](https://doi.org/10.1103/PhysRev.78.695)

[5] E. L. Hahn (1950). Spin Echoes. *Physical Review* 80, 580–594. [DOI](https://doi.org/10.1103/PhysRev.80.580)

[6] S. S. Wilks (1938). The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses. *The Annals of Mathematical Statistics* 9, 60–62. [DOI](https://doi.org/10.1214/aoms/1177732360)

### Technical companion material

The [extended report](REPORT.md) contains the earlier figures and detailed analyses. The [physics audit](PHASE5_PHYSICS_AUDIT.md) and [statistical audit](PHASE5_STATISTICS_AUDIT.md) describe the checks, optimization methods and limitations.
