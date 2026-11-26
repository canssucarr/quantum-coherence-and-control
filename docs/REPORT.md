# Extended technical report · Phases 0–4

This companion preserves the detailed earlier figures and study outputs. See the [final integrated report](FINAL_REPORT.md) for Phase 5 finite-pulse inference, calibration and release validation.

## Module 1 closed-system benchmark

### Research question

How do emitter–cavity coupling and frequency mismatch govern the amount and timing of excitation transfer? We initialize the atom in $|e\rangle$ and the cavity in $|0\rangle$ and measure $P_{g,1}(t)$, the probability of finding one photon and the atom in its ground state. This probability equals the expected photon number in the one-excitation subspace.

### Model and methods

We use a two-level emitter coupled to a single quantized mode in the rotating-wave approximation. The atom-first tensor basis is ordered by $|g\rangle,|e\rangle$ and then by photon number. In the cavity rotating frame, the block in basis $\{|e,n\rangle,|g,n+1\rangle\}$ is

```math
\frac{H_n}{\hbar} =
\begin{pmatrix}
\Delta & g\sqrt{n+1}\\
g\sqrt{n+1} & 0
\end{pmatrix},
\quad
\Omega_n = \sqrt{\Delta^2+4g^2(n+1)}.
```

Here $g$ and $\Delta=\omega_a-\omega_c$ are angular frequencies. The simulation reports $g/g_{\mathrm{ref}}$, $\Delta/g_{\mathrm{ref}}$, $\tau=g_{\mathrm{ref}}t$, and $E/(\hbar g_{\mathrm{ref}})$ using a fixed positive reference rate. An angular frequency $\omega$ corresponds to ordinary frequency $\omega/(2\pi)$. Conservation of the total excitation makes $D=2$ cavity levels sufficient for the $n=0$ experiment. [Conventions and derivation](THEORY.md)

The independent NumPy implementation constructs the entire tensor Hamiltonian from ladder operators and evolves it by spectral decomposition. An alternative SciPy implementation integrates the complex Schrödinger equation with adaptive DOP853. QuTiP builds the same physical model using its own basis and tensor operators and evolves it with the Adams integrator. The analytical solution gives $P_{g,n+1}(t)=[4g^2(n+1)/\Omega_n^2]\sin^2(\Omega_n t/2)$.

### Numerical experiments

![Resonant and detuned population dynamics](../results/atom_photon/figures/population_dynamics.png)

**Figure 1.** Numerical trajectories (lines) and analytical predictions (markers) for $g/g_{\mathrm{ref}}=1$, from $\tau=0$ to $8$. Both systems conserve one excitation. On resonance the computed photon probability reaches 1.000 at the analytical first peak $\tau=1.571$. At $\Delta/g_{\mathrm{ref}}=2$ it reaches 0.500 at $\tau=1.111$. Detuning increases $\Omega_0$ while reducing the exchange amplitude. The full-trajectory population discrepancy is at most $1.11\times10^{-15}$. [Vector PDF](../results/atom_photon/figures/population_dynamics.pdf)

![Peak excitation transfer versus emitter coupling and detuning](../results/atom_photon/figures/peak_transfer.png)

**Figure 2.** Transfer at each analytically predicted first maximum, computed using the full tensor Hamiltonian over 7,865 pairs spanning $0.15\le g/g_{\mathrm{ref}}\le2$ and $-6\le\Delta/g_{\mathrm{ref}}\le6$. Each pixel can correspond to a different evolution time. The maximum probability discrepancy from the closed form is $9.99\times10^{-16}$. The maximum is even in detuning and depends only on $|\Delta/g|$. At least 90% transfer requires $|\Delta|\le 2|g|/3$ and access to a transfer maximum. The rising oscillation frequency with detuning therefore cannot by itself establish control performance. [Vector PDF](../results/atom_photon/figures/peak_transfer.pdf)

![Dressed one-excitation spectrum and uncoupled energies](../results/atom_photon/figures/dressed_energies.png)

**Figure 3.** The one-excitation block was diagonalized at 241 detunings with $g/g_{\mathrm{ref}}=1$. The bare energy lines cross at zero detuning. The dressed branches avoid the crossing, with a computed resonant gap of $2\hbar g_{\mathrm{ref}}$. The largest dressed energy discrepancy is $8.88\times10^{-16}$ in units of $\hbar g_{\mathrm{ref}}$. The gap divided by $\hbar$ is the resonant angular frequency of the population oscillation. [Vector PDF](../results/atom_photon/figures/dressed_energies.pdf)

### Numerical validation

The [validation record](../results/validation.json) covers nine excitation doublets across $n=0,1,2$ and both signs of detuning plus resonance. It locates the first transfer maximum numerically to infer $\Omega_n$ independently of the analytical peak times used in Figure 2.

| Diagnostic | Observed error or bound | Acceptance criterion |
| --- | ---: | ---: |
| Maximum doublet transfer probability error | $1.50\times10^{-15}$ | $5\times10^{-13}$ |
| Maximum angular frequency error from numerical peak timing, in $g_{\mathrm{ref}}$ units | $4.04\times10^{-8}$ | $10^{-6}$ |
| State norm error, spectral | $2.22\times10^{-16}$ | $5\times10^{-13}$ |
| Density matrix trace and Hermiticity errors, spectral | $6.66\times10^{-16}$ and $5.55\times10^{-17}$ | $5\times10^{-13}$ each |
| Minimum density matrix eigenvalue, spectral | $-4.80\times10^{-16}$ | absolute deviation at most $5\times10^{-13}$ |
| Excitation and rotating-frame energy expectation drift, spectral | $1.11\times10^{-15}$ and $4.44\times10^{-16}$ | $5\times10^{-13}$ each |
| Tight SciPy DOP853 maximum state-component difference from spectral | $2.45\times10^{-11}$ | $5\times10^{-9}$ |
| Tight QuTiP Adams maximum state-component difference from spectral | $4.23\times10^{-10}$ | $5\times10^{-9}$ |

The small negative eigenvalue is within roundoff of zero for a rank-one density matrix. The SciPy maximum state-component difference fell from $2.76\times10^{-6}$ to $2.50\times10^{-9}$ to $2.45\times10^{-11}$ for $(\mathrm{rtol},\mathrm{atol})$ pairs $(10^{-6},10^{-8})$, $(10^{-9},10^{-11})$, and $(10^{-11},10^{-13})$. At the tightest setting the QuTiP population difference was $5.73\times10^{-10}$. QuTiP's output normalization was disabled to expose norm drift. Initial vacuum and zero-coupling cases agreed with the stationary-state and pure-phase solutions.

For $n=0$, increasing the cavity dimension from 2 to 5 produced zero measured change in the tested population array. For $n=2$, dimensions 4 and 7 also gave zero measured change. Deliberately clipping the exchange partner gave a maximum absolute population discrepancy above 0.999999 for each tested sector. The result verifies the predicted minimum cutoff for these initial states and Hamiltonians.

### Scientific review and limitations

- These curves are dimensionless simulations of a closed model. They cannot establish a decay rate, strong-coupling criterion, linewidth, or experimental transfer efficiency. The separate experimental precedent is summarized in the [theory notes](THEORY.md#relation-to-experiment-and-later-modules).
- The peak-transfer map assumes control over the waiting time at each sweep point. An experiment with a common deadline or finite lifetime can give a different ranking. On resonance $t_*=\pi/(2|g|)$, so arbitrarily small nonzero coupling approaches perfect transfer only after a long wait.
- The plotted transfer probabilities describe the fixed input $|e,0\rangle$. A phase-sensitive regression test also confirms the resonant mapping of a vacuum–excitation superposition including the $-i$ relative phase for positive $g$. Characterizing lossy transfer of arbitrary states will require density operators and a declared target phase.
- The rotating-wave approximation, single-mode description, and two-level emitter restrict the model. A larger photon basis is required when initial support or additional Hamiltonian terms reach higher sectors. The current truncation result applies to the model and states tested here.

## Module 1 open-system investigation

### Research question

Can one cavity setting maximize both transfer into the mode and escape through the cavity channel? How much do the damping poles and a population-transfer measurement tell us about those objectives and the fidelity of a photonic qubit?

### Methods

The model uses two independent zero-temperature Markovian loss channels, $\sqrt{\kappa}a$ and $\sqrt{\gamma}\sigma_-$. Rates are divided by $g_{\mathrm{ref}}$ and denote population decay. Unless stated otherwise, the initial state is $|e,0\rangle$. The time horizon is $0\le\tau\le8$. SciPy DOP853 solves the full Lindblad matrix equation and integrates both emission channels. The exact one-excitation reduction gives fast sweeps. QuTiP independently builds the operators and solves the master equation with normalization disabled. [Open-system derivations](OPEN_THEORY.md)

The peak search brackets positive-to-negative crossings of $dP_c/d\tau$ on a grid scaled to the closed population period, refines each bracket with Brent's method ($10^{-11}$ time tolerance), and compares the resulting peaks and both endpoints. When probabilities tie within the declared relative tolerance $2\times10^{-12}$, it reports the earliest time. Repeating both maps with 128 instead of 64 samples per closed period shifted the maximum probability by at most $1.12\times10^{-15}$ and the optimum time by $3.76\times10^{-12}$. This is a convergence check on the sampled domains. [Run configuration and measurements](../results/open_atom_photon/summary.json)

### A. Transfer and damping

![Excitation dynamics and emission probabilities](../results/open_atom_photon/figures/dissipative_dynamics.png)

**Figure 4.** Full density-matrix trajectories at $g/g_{\mathrm{ref}}=1$. The top row shows the atomic excitation, intracavity photon, and joint vacuum. The total atomic ground population is the sum of the photon and joint vacuum populations. The bottom row accounts for the two emission channels and surviving excitation. [Vector PDF](../results/open_atom_photon/figures/dissipative_dynamics.pdf)

| Case $(\Delta,\kappa,\gamma)/g_{\mathrm{ref}}$ | Peak $P_c$ and $\tau_*$ | Closed peak at the same detuning | Second to first peak ratio | Cavity, atomic, remaining at $\tau=8$ |
| --- | --- | --- | ---: | --- |
| Closed $(0,0,0)$ | 1.000 at 1.571 | 1.000 at 1.571 | 1.000 | 0, 0, 1 |
| Balanced $(0,0.25,0.25)$ | 0.686 at 1.446 | 1.000 at 1.571 | 0.456 | 0.426, 0.439, 0.135 |
| Leakage dominated $(0,0.90,0.08)$ | 0.506 at 1.354 | 1.000 at 1.571 | 0.207 | 0.882, 0.096, 0.022 |
| Detuned $(1.50,0.40,0.15)$ | 0.460 at 1.171 | 0.640 at 1.257 | 0.509 | 0.417, 0.406, 0.177 |

At balanced loss the populations follow the closed oscillation multiplied by $e^{-\Gamma t}$. This envelope shifts the maximum earlier even though the oscillation frequency is unchanged. The second-to-first peak ratio gives a directly interpretable measure of how much visible exchange remains. In the leakage-dominated example the cavity only holds half the excitation at its best instant, yet it releases nearly 88% of preparations through its loss channel by $\tau=8$.

### B. Competing channels and extraction optimum

![Peak intracavity transfer and extraction dependence on leakage](../results/open_atom_photon/figures/extraction_tradeoff.png)

**Figure 5.** With $g/g_{\mathrm{ref}}=1$, $\Delta=0$, and $\gamma/g_{\mathrm{ref}}=0.4$, scan $0\le\kappa/g_{\mathrm{ref}}\le6$. The peak intracavity probability is greatest at zero leakage, at 0.744. The $\tau=8$ cavity-channel yield peaks at 0.694 for $\kappa/g_{\mathrm{ref}}=2.008$, where the peak intracavity probability is 0.227. The analytical infinite-window optimum is $\kappa=2g$ with yield 0.69444. A shorter deadline $\tau=1$ shifts the simulated optimum to $\kappa/g_{\mathrm{ref}}\approx3.92$ and limits the yield to 0.275. [Vector PDF](../results/open_atom_photon/figures/extraction_tradeoff.pdf)

The two objectives favor different leakage rates. Small leakage lets the photon build up but gives it time to return to the atom. Very large leakage inhibits the buildup of the cavity amplitude and competes poorly against atomic decay when the effective transfer rate is small. Intermediate leakage balances those effects. The cavity-channel yield integrates the flux $\kappa P_c$ and satisfies $I_c+I_a+P_e+P_c=1$. This ideal yield includes every cavity loss. A useful external port contributes only its fraction of the total cavity leakage before collection and detection losses.

### C. Four-parameter exploration

![Peak probability, optimum time, and cavity-channel yield maps](../results/open_atom_photon/figures/transfer_maps.png)

**Figure 6.** The upper row varies coupling and signed detuning at $(\kappa,\gamma)/g_{\mathrm{ref}}=(0.10,0.08)$. The lower row varies cavity and atomic loss at $g/g_{\mathrm{ref}}=1$ and $\Delta=0$. The three columns use separate color scales for peak intracavity probability, earliest optimum time, and cavity-channel yield by $\tau=8$. The 50%, 75%, and 90% contours mark peak population targets. At the 90% threshold, 256 of 3,111 upper-row points and 9 of 3,185 lower-row points meet the target. These are counts on declared grid slices. All 6,296 points conserve the probability budget within $2.23\times10^{-15}$. [Vector PDF](../results/open_atom_photon/figures/transfer_maps.pdf)

Higher coupling widens the detuning interval that permits strong population transfer and shortens the interaction time. Detuning can shorten the time to a weak peak. The yield panel shows that increasing cavity leakage from zero improves finite-time extraction over part of the resonant loss plane even as the population target becomes harder to meet. When atomic emission is absent and the cavity leak and coupling are both nonzero, eventual cavity escape is certain. The finite-window panel can still show low yield because some excitation remains at the deadline.

### D. Resonant dynamical regimes

![Damping poles and comparison with Lindblad trajectories](../results/open_atom_photon/figures/resonant_regimes.png)

**Figure 7.** On resonance at $g/g_{\mathrm{ref}}=1$, varying the imbalance at fixed $(\kappa+\gamma)/g_{\mathrm{ref}}=6$ crosses the predicted boundary $|\kappa-\gamma|=4g$. The analytical pole solution (markers) and density-matrix integration (curves) match within $8.27\times10^{-12}$ in photon probability. The maximum peak-time discrepancy is $1.35\times10^{-8}$ in dimensionless time. The balanced case has oscillatory poles but only a 0.053 first peak. [Vector PDF](../results/open_atom_photon/figures/resonant_regimes.pdf) · [Numerical comparison](../results/open_atom_photon/regimes.json)

The two overdamped pairs $(\kappa,\gamma)/g_{\mathrm{ref}}=(5.75,0.25)$ and $(0.25,5.75)$ share the plotted photon curve and the same peak of 0.070. Their cavity yields by $\tau=8$ are 0.705 and 0.0306, respectively. Swapping rates preserves the resonant pole separation and changes the flux prefactor by a factor of 23. Even a full measurement of $P_c(t)$ alone would leave these two extraction efficiencies indistinguishable. This crossover classifies the resonant poles. Spectral resolution and high-fidelity state transfer require their own criteria.

### E. Intracavity qubit fidelity

![State-transfer fidelity and no-jump success](../results/open_atom_photon/figures/state_transfer_fidelity.png)

**Figure 8.** Transfer of arbitrary pure atomic inputs to a vacuum–one-photon qubit. Each protocol fixes the readout time at its earliest population maximum and applies one input-independent phase correction. The ideal no-jump results assume perfect monitoring of both loss channels. [Vector PDF](../results/open_atom_photon/figures/state_transfer_fidelity.pdf) · [Fidelity data and settings](../results/open_atom_photon/fidelity_summary.json)

| Case | Phase-corrected unconditional mean / worst | No-jump accepted mean / worst | Mean / minimum no-jump success |
| --- | --- | --- | --- |
| Closed resonant | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| Balanced $\kappa/g_{\mathrm{ref}}=\gamma/g_{\mathrm{ref}}=0.25$ | 0.890 / 0.686 | 0.990 / 0.984 | 0.848 / 0.697 |
| Detuned $\Delta/g_{\mathrm{ref}}=1$, fast leakage $\kappa/g_{\mathrm{ref}}=3$, $\gamma/g_{\mathrm{ref}}=0.2$ | 0.658 / 0.157 | 0.740 / 0.263 | 0.799 / 0.598 |

On closed resonance the photon component acquires $-i$. Without correcting it, an equatorial input has target overlap 0.500 despite perfect transfer from $|e\rangle$. With losses, postselection removes jump-induced vacuum but retains residual atomic excitation. The increase in conditional fidelity therefore comes with an input-dependent probability of acceptance. These numbers characterize an intracavity qubit. A flying photonic qubit requires coherent input–output modelling of a specified temporal mode.

### Validation and research review

| Test | Maximum discrepancy or bound |
| --- | ---: |
| Full density matrix compared with independent QuTiP | $1.42\times10^{-11}$ |
| Full density matrix compared with reduced amplitudes | $1.08\times10^{-11}$ |
| Trace error / Hermiticity error / minimum eigenvalue | $8.88\times10^{-16}$ / 0 / $-3.57\times10^{-12}$ |
| Integrated channel balance error | $6.66\times10^{-16}$ |
| Finite-time reduced yields versus Lindblad flux integration | $6.77\times10^{-13}$ |
| Zero-loss / zero-coupling / equal-decay errors | $1.06\times10^{-11}$ / $1.08\times10^{-11}$ / $8.67\times10^{-12}$ |
| Population change, two versus five Fock levels | $1.73\times10^{-11}$ |

Reducing the SciPy tolerance pair from $(10^{-6},10^{-8})$ to $(10^{-9},10^{-11})$ and $(10^{-11},10^{-13})$ lowered the maximum density error from $1.03\times10^{-6}$ to $1.35\times10^{-9}$ to $1.11\times10^{-11}$. The worst negative eigenvalue is within the declared numerical tolerance of an exact positive state. The validation code leaves the trajectory unmodified. The one-excitation reduction and phase-sensitive partial trace are also covered by regression tests. [Full validation settings and thresholds](../results/open_atom_photon/validation.json)

The results identify operating trade-offs for passive release of one prepared excitation. Parameters are dimensionless and were chosen for the numerical investigation. No ytterbium transition, measured device loss, output coupling fraction, or detector response was fitted. An apparatus-specific extension would require calibrating these inputs, modelling the useful port and traveling mode, and checking additional degrees of freedom against the intended experiment. The idealized two-level model predicts intracavity dynamics. Its simulated qubit fidelity and channel counts cannot establish the performance of a collected traveling mode. The [regression audit](MODULE_A_AUDIT.md) reproduced the numerical datasets and verified the optional dependency handling.

## Module B collective emission and controlled release

### Research question

Under what perturbations does a dark excitation become radiative, and what distinguishes irreversible loss during storage from release through a shared channel? Module A followed excitation through competing loss channels. Module B uses the same density-matrix and count balance tools to investigate destructive interference between two emitters, then extends the ideal shared-emission calculation to finite ensembles.

### B1–B2. State preparation and bath correlations

![Bright, dark, and localized excitation dynamics](../results/collective/figures/two_emitter_baselines.png)

**Figure 9.** Two emitters with per-site reference rate $\Gamma_{\rm ref}$. At equal site couplings these baths have bright/dark rate pairs $(1,1)$ for independent, $(2,0)$ for fully collective, $(2.2,0.2)$ for coexisting collective and local loss, and $(1.7,0.3)$ for partial correlation $\eta=0.7$. The localized input leaves half an excitation trapped under ideal collective loss and develops site coherence approaching $-1/4$. Independent emission produces no coherence from this input. The full site populations, bright/dark decomposition, ground population and both coherence components are saved. [Figure PDF](../results/collective/figures/two_emitter_baselines.pdf) · [Benchmark dataset](../results/collective/baselines.json)

The relative sign of the site amplitudes changes the radiation rate without changing their initial marginal populations. A local bath can still resolve which emitter decayed and removes the destructive interference from its own emission channel. Partial correlation was implemented with nonnegative even and odd decay modes. [Derivations and model conventions](COLLECTIVE_THEORY.md)

### B3. Robustness and population lifetimes

![Single-perturbation dark-state breakdown](../results/collective/figures/dark_mechanisms.png)

**Figure 10.** Starting in nominal $|D\rangle$, four separate perturbations change the target population, bright occupation and emission in different ways. The horizon is $\tau=40$. Rates and detuning in this table are divided by $\Gamma_{\rm ref}$. [Figure PDF](../results/collective/figures/dark_mechanisms.pdf) · [Numerical results](../results/collective/robustness.json)

| Perturbation | First $P_D=1/e$ time | $P_D(40)$ | Peak total flux | Dominant outcome |
| --- | ---: | ---: | ---: | --- |
| Frequency mismatch $\delta=0.35$ | 16.860 | 0.0851 | 0.0518 | Coherent mixing followed by collective decay |
| Coupling imbalance $\epsilon=0.80$ | No crossing | 0.3718 | 0.7805 | Prompt release followed by a rotated dark component |
| Local dephasing $\phi=0.12$ | 8.832 | 0.0109 | 0.0957 | Incoherent mixing followed by collective decay |
| Independent loss $\gamma_i=0.08$ | 12.500 | 0.0408 | 0.0800 | Direct loss without bright generation |

Coupling imbalance leaves 0.6098 excitation even though the original dark-state target overlap tends to 0.3718. A first-passage lifetime is undefined in this case because the plateau exceeds $1/e$. Independent decay emits 0.9592 excitations by the deadline with no bright generation. Local dephasing alone conserves excitation instantaneously, but it creates population on which the shared radiative channel acts.

![Dark-state lifetimes, asymptotic leakage and robustness map](../results/collective/figures/dark_robustness.png)

**Figure 11.** The first-crossing study uses a horizon of 40, with missing times when a crossing is absent. The 3,185-point mismatch–dephasing map measures $P_D$ at $\tau=20$. Forty-eight numerical late-time fits reproduced the exact population pole within $4.85\times10^{-8}$ relative error. The weak-mixing approximation $\delta^2/\Gamma_B$ stayed within 5% through $\delta/\Gamma_{\rm ref}=0.423$ on the sampled grid. It was 36% low at 0.96, close to the mode-coalescence point at 1. [Figure PDF](../results/collective/figures/dark_robustness.pdf)

The quadratic approximation comes from eliminating the rapidly decaying bright amplitude. The exact slow pole and direct integration determine where that approximation is useful. The first $1/e$ crossing of $P_D$, the slow exponential rate inferred from surviving excitation, and the decay of an off-diagonal density element are separate quantities. The optional full Liouvillian spectrum was deferred. The reported slow pole belongs to a derived two-amplitude reduction.

### B4. Finite ensembles and initial preparation

![Finite-emitter Dicke-ladder comparisons](../results/collective/figures/dicke_emission.png)

**Figure 12.** Forty-two comparisons for $N=2$ through 8 across fully inverted, symmetric partial, and localized preparations. Each bath has the same decay-matrix diagonal. The collective result is a symmetric-ladder calculation when the initial state belongs to that sector. The localized case retains a nonradiating component outside the symmetric one-excitation state. The population ladder was checked against full tensor dynamics for $N=2$ through 4. [Figure PDF](../results/collective/figures/dicke_emission.pdf) · [Numerical results](../results/collective/dicke_summary.json)

For $N=8$ with full inversion the collective peak is 15.252 at $\tau=0.228$, compared with 8 at $\tau=0$ for independent decay. A symmetric four-excitation preparation begins with the maximum flux 20, compared with 4 for independent decay. One localized excitation instead starts at flux 1 in either bath. The collective model emits 0.125 and traps 0.875, while the independent model emits 0.999665 by $\tau=8$. Initial preparation controls the result as much as ensemble size. The study tests finite ensembles and makes no asymptotic scaling inference.

### B5. Controlled release and storage loss

![Timed mixing and collective release from a dark state](../results/collective/figures/dark_release.png)

**Figure 13.** The ideal dark state stores one excitation until a mismatch pulse turns on at $\tau=4$. A rectangular pulse of width 3 and mismatch 1 yields a flux peak of 0.2707 at $\tau=6$, reaches 5% released at $\tau=4.818$, and emits 0.6888 into the shared channel by $\tau=12$. Continuous static mixing starts at time zero and reaches the same peak at $\tau=2$. Direct bright preparation gives an immediate peak of 2. The onset/mismatch scan includes 4,182 points across both local-loss settings. [Figure PDF](../results/collective/figures/dark_release.pdf) · [Numerical results](../results/collective/release.json)

With independent loss at 0.06, only 0.7866 survives at the trigger. The same pulse yields 0.4782 into the shared channel, while 0.3703 leaves through independent channels by the same deadline. The switch sets the timing, but waiting reduces the available excitation whenever storage loss remains. This simulated release begins with at most one excitation and has no sequence of correlated emissions through which an avalanche could develop.

For the scanned pulse strengths at this loss rate, the best shared yield at trigger time 4 was 0.7157 at mismatch 1.85. Raising the mismatch to 2.5 increased the peak flux from 0.4035 to 0.5385 but reduced the yield to 0.6918. A stronger pulse can drive population back toward the dark subspace before switching off. At mismatch 1.85, moving the trigger from 0 to 4 to 8 reduced yield from 0.9098 to 0.7157 to 0.5630, following the exponential storage survival for a fixed post-trigger observation window.

### Summary and numerical review

![Storage, leakage, enhancement and timed release summary](../results/collective/figures/collective_summary.png)

**Figure 14.** The four panels summarize protection by a common bath, the weak-mismatch leakage law, finite-ensemble peak enhancement, and the delayed release produced by scheduled mixing. [Figure PDF](../results/collective/figures/collective_summary.pdf)

| Check | Measured error |
| --- | ---: |
| Two-emitter full matrix versus independently assembled QuTiP | $2.75\times10^{-12}$ |
| Two-emitter analytical populations and count | $3.01\times10^{-12}$ |
| Worst trace / Hermiticity error in the combined case | $8.88\times10^{-16}$ / $1.11\times10^{-16}$ |
| Minimum eigenvalue in the combined case | $-5.34\times10^{-17}$ |
| Robustness reduction versus full density evolution | $1.64\times10^{-11}$ |
| Pulse propagation versus full piecewise integration | $1.24\times10^{-12}$ |
| Dicke flux versus full tensor dynamics, $N\le4$ | $1.15\times10^{-10}$ |

For the combined-channel trajectory, tightening DOP853 tolerances from $(10^{-6},10^{-8})$ to $(10^{-9},10^{-11})$ and $(10^{-11},10^{-13})$ reduced the maximum difference from a tighter reference from $9.60\times10^{-8}$ to $1.62\times10^{-10}$ and $2.57\times10^{-12}$. The $2\times10^{-9}$ elementwise validation limit allows small platform-dependent solver variation while remaining far below plotted differences. The $2\times10^{-11}$ invariant limit bounds trace, Hermiticity, balance and negative numerical eigenvalue deviations. [Two-emitter validation](../results/collective/validation.json)

The largest count-balance residuals were $6.22\times10^{-15}$ in the robustness and finite-ensemble datasets and $8.88\times10^{-16}$ in the release scan. In the Dicke calculation the smallest rung probability was $-4.37\times10^{-12}$ during late-time interpolation, within the $5\times10^{-11}$ tolerance. Tightening the integration changed peak flux by at most $1.13\times10^{-13}$. No negative values were clipped. The final suite reported **57 passes, zero failures and zero skips**, including both marked QuTiP tests. With QuTiP unavailable, the Module A audit recorded 30 passes and one explicit dependency skip. [Audit and reproducibility](MODULE_A_AUDIT.md)

### Critical assessment

- **Physics and mathematics.** Positive decay matrices, analytical limits, count balance, and independent propagation checks support the model. A common phase and a memoryless bath are strong idealizations. No optical geometry, delays, coherent dipole exchange, or directional photon statistics were calculated.
- **Research depth.** The bright/dark states and Dicke rates recover established physics. The comparison of distinct perturbations at chosen strengths, leakage approximation error analysis, and timed release sweep are independently designed numerical experiments. A researcher may want a measured or first-principles decay matrix before treating the results as device predictions.
- **Numerics and code.** The independent tensor and reduced paths help catch errors in the assumed symmetry. Their agreement is tested only on the declared cases. The $N\le8$ results use an ideal ladder and do not test symmetry breaking at the larger sizes. The readout is primarily population and flux, with no measurement model or uncertainty estimates.

## Module C spin control and precision measurement

### Research question and conventions

How does phase coherence control the quality of a spin rotation and the precision of a magnetic-field estimate? We simulate an initialized spin-½, ground-directed energy relaxation, Markovian pure dephasing, and a Gaussian distribution of static offsets. We then use an ideal pulse model with calibrated contrast to generate synthetic Ramsey counts. The signed estimate is $b=B_{\rm ref}-B$, in $\mu$T, with $\Delta=\gamma b$. Times use ms and angular frequencies use rad/ms. All reported measurements are synthetic. [Theory and derivations](SPIN_THEORY.md)

![Ramsey quadratures, refocusing, finite-shot error and optimal interrogation](../results/spin/figures/spin_summary.png)

**Figure 15.** A phase-shifted Ramsey readout supplies complementary information. Echo recovers part of the free-induction signal in the presence of static spread. The matched estimator approaches its local information scale at larger shot counts. The bottom-right curves show the continuous interrogation time optima over the declared resource constraints. [Vector PDF](../results/spin/figures/spin_summary.pdf)

### C1–C3. Coherent control and relaxation

- **Larmor precession.** Numerical and analytical trajectories agree within $3.54\times10^{-10}$ in Pauli expectation values. A 16-point field sweep over $0.5$–$8\,\mu$T verifies the linear Zeeman frequency with maximum frequency fit error $1.37\times10^{-11}$ rad/ms. The Bloch-sphere trajectories show constant polar angle for a static longitudinal field. [Larmor trajectories](../results/spin/figures/spin_larmor.pdf)
- **Rabi control.** Resonant and detuned trajectories match the generalized Rabi formula within $7.79\times10^{-11}$ in probability. At the nominal $X_\pi$ duration with $\Omega=1$ rad/ms, detuning of 1 rad/ms reduces inversion to 0.317 and average gate fidelity to 0.544. Resonant $T_1=8$ ms and $T_\phi=12$ ms give 0.812 and 0.823, respectively. A $Y_\pi$ phase error still gives unit inversion for $|0\rangle$ while giving average fidelity $1/3$ to $X_\pi$. Quantifying axis, phase, and damping matters for arbitrary inputs. [Rabi trajectories](../results/spin/figures/spin_rabi.pdf) · [Pulse robustness maps](../results/spin/figures/pulse_robustness.pdf)
- **Relaxation.** The combined Markovian model gives $T_2=6.857143$ ms, fitted within $2.46\times10^{-10}$ ms. Static spread of 0.45 rad/ms alone gives Gaussian $T_2^*=3.142697$ ms. With both static and Markovian contributions, the combined first $1/e$ time is 2.503991 ms. The exponential and Gaussian envelopes have different physical origins. [Relaxation and inhomogeneous decay](../results/spin/figures/spin_relaxation.pdf) · [Control results and fit errors](../results/spin/control.json)

### C4–C5. Ramsey and Hahn echo

The ideal Ramsey signal agrees with the derived phase convention to $4.44\times10^{-16}$. Finite pulses of drive 4 rad/ms require 0.393 ms for the first $\pi/2$ rotation and accumulate detuning during the drive. At a 3 ms free wait the maximum absolute finite-versus-ideal probability difference reaches 0.655 over $|\Delta|\le3$ rad/ms. Within $|\Delta|\le0.45$ rad/ms it is 0.109. This limits the range over which instantaneous-pulse inference is a good physical approximation. [Ramsey fringes and visibility](../results/spin/figures/ramsey_interferometry.pdf)

With static spread and Markovian noise, the normalized transverse signal at an 8 ms total free wait is 0.000737 in free induction, 0.4803 with ideal echo, and 0.4405 with finite preparation and refocusing pulses. Refocusing area errors of $-20\%$ and $+20\%$ reduce that last value to 0.400 and 0.395. Ideal echo cancels fixed detuning in both free intervals but leaves $e^{-t/T_2}$ from Markovian decay. Doubling Gaussian quadrature order from 32 to 64 changes the finite echo by at most $4.96\times10^{-10}$ on the plotted grid. Full Lindblad integration agrees with finite-pulse Bloch propagation within $5.39\times10^{-14}$ in the tested echo. [Echo and pulse imperfections](../results/spin/figures/hahn_echo.pdf) · [Sequence settings and errors](../results/spin/sequences.json)

### C6–C8. Synthetic counts, identifiability and calibrated uncertainty

The primary synthetic experiment uses $b=1.65\,\mu$T with independently sampled binomial counts at 1.2, 3 and 5 ms and analyzer phases $0$ and $\pi/2$. The base readout contrast is 0.94 and the damped model uses $T_2=3.8$ ms. A single 5 ms cosine arm has indistinguishable probabilities at $-3.047$, $-1.650$, $1.650$ and $3.047\,\mu$T. The shortest two-quadrature setting has a period of $19.57\,\mu$T and identifies the field over the assumed $[-5,5]\,\mu$T acquisition interval. This requires coarse prior calibration of field offset and known analyzer phases. A predetermined example fit estimated $1.055\,\mu$T with an approximate 95% likelihood-ratio set $[0.656,1.450]\,\mu$T$, which missed the simulated truth. [Synthetic data and likelihood figure](../results/spin/figures/ramsey_inference.pdf)

| Total shots | Matched RMSE ($\mu$T) | Matched bias ($\mu$T) | Local CRB SD ($\mu$T) | Matched LR coverage | Coverage when ignoring decoherence |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 0.8294 | -0.0318 | 0.5295 | 94.1% | 63.9% |
| 360 | 0.2409 | +0.0093 | 0.2368 | 94.5% | 81.3% |
| 1,800 | 0.1089 | -0.0048 | 0.1059 | 94.2% | 87.5% |

Each row and scenario uses 1,000 independent synthetic trials under seeded NumPy streams. The matched standard deviations were 0.8292, 0.2409 and 0.1088 $\mu$T. The coverage Monte Carlo standard errors were about 0.7 percentage points for the matched model. Wilson bounds and the Monte Carlo error of the bias are stored separately. The likelihood-ratio coverage calculation tests membership of the full confidence set, including disconnected components. Switching between likelihood peaks can degrade finite-shot precision even when a noise-free design is identifiable.

Ignoring decay at 1,800 shots happens to give a lower RMSE at the selected true field, while losing coverage. Across the separately sampled reconstruction sweep the worst mean field error was approximately $0.20\,\mu$T with the wrong model and $0.03\,\mu$T with the matched model. This is a result of model misspecification, regardless of how narrow the distribution looks at one field. The local CRB assumes the actual probability model and regular locally unbiased estimation. The fit's measured error need not equal it at finite sample sizes. [Bias, spread, RMSE and coverage plots](../results/spin/figures/metrology_monte_carlo.pdf) · [Seeds and statistics](../results/spin/metrology_summary.json)

### C9. Interrogation time under different resource budgets

For exponential coherence and a locally calibrated quadrature, the per-shot information is proportional to $t^2e^{-2t/T_2}$. A fixed clock time introduces a divisor $t+d$ from the cycle duration. At $T_2=6$ ms the optimum is **6 ms** for fixed shots, **3 ms** for fixed clock time without overhead, and **4 ms** for 2 ms overhead. With 1,200 ms available, the clock-time cases fit 400 and 200 shots, respectively. Their local CRB standard deviations are $0.1093$ and $0.1369\,\mu$T, under the same clock budget. The separate fixed-shot example gives $0.1274\,\mu$T from 200 shots. These budgets should be stated when comparing precision.

Without decoherence the continuous optima reach the 20 ms scan cap. With 2 ms overhead and an integral shot count, 55 shots at 19.818 ms outperform the longest allowed interrogation in the illustrated clock budget. A direct scalar optimizer agreed with the analytical continuous curves within $3.28\times10^{-7}$ ms. These are local design results with a known analyzer quadrature. They do not remove the global aliasing constraint. [Interrogation design](../results/spin/figures/interrogation_design.pdf) · [Budget and optimum values](../results/spin/interrogation_design.json)

### Validation, limitations and critical assessment

An independently assembled QuTiP spin trajectory agreed to $1.05\times10^{-11}$ per density-matrix element. The trace residual was $2.22\times10^{-16}$ and the smallest eigenvalue was $-2.78\times10^{-17}$. Tightening SciPy tolerances from $(10^{-6},10^{-8})$ to $(10^{-9},10^{-11})$ and $(10^{-11},10^{-13})$ reduced the maximum trajectory error against a tighter reference from $6.11\times10^{-7}$ to $5.95\times10^{-10}$ and $7.54\times10^{-12}$. The analytic Fisher information was checked against a finite-difference derivative. The likelihood grid refinement changed a fitted offset by at most $1.59\times10^{-7}\,\mu$T in its recorded check. These numerical errors are separate from the Monte Carlo sampling variability and model bias. [Solver validation](../results/spin/validation.json) · [Statistical validation](../results/spin/metrology_summary.json)

The spin and echo models recover established magnetic-resonance physics. Comparing inference under dephasing-model misspecification and optimizing interrogation under stated shot and clock budgets are independently designed computational experiments. The relevant limits are the two-level polarized model, assumed phase and contrast calibration, no detector drift or correlated shots, ideal pulses in the statistical model, and local quadrature in the design analysis. Real NMR acquisition may require finite-temperature polarization, ensemble detection and readout calibration. This project demonstrates modelling and statistical analysis. It establishes no hardware experience, device sensitivity or quantum advantage.

The [Phase 5 report](FINAL_REPORT.md) follows up with a joint contrast–field fit and explicit pulse and calibration sensitivity. Two-spin control, composite pulses and entangled metrology were deferred for independent review.

### How the modules connect

The three modules apply Hamiltonian propagation, density matrices, analytical reductions and separate observables to different tasks. In Module A, maximizing intracavity population can give zero cavity extraction. In Module B, protecting an excitation can suppress its release, and a stronger pulse can increase peak flux while reducing integrated yield. In Module C, longer interrogation gives greater phase accumulation but competes with lost contrast and fewer shots. The patterns are comparable, while each model retains its own measure of performance and assumptions.
