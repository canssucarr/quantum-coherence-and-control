# Phase 5 physics audit

The atom–photon and collective-emission results were checked against their archived data, independent equations and fresh solver runs. The pre-edit full suite passed all 91 tests, including all three QuTiP-marked tests. The focused Module A and B regression run after the uncoupled-limit fix passed all 58 tests in 5.17 seconds, including the corresponding marked tests. The standalone closed-system validator also ran its QuTiP comparison.

## Module A · Atom–photon transfer

The cavity rotating-frame Hamiltonian uses $\Delta=\omega_a-\omega_c$. In the ordered basis $\{|e,n\rangle,|g,n+1\rangle\}$, its diagonal is $(\Delta,0)$ and its off-diagonal is $g\sqrt{n+1}$. This gives the frequency $\Omega_n=\sqrt{\Delta^2+4g^2(n+1)}$, first transfer time $\pi/\Omega_n$ for $g\ne0$, and transfer contrast $4g^2(n+1)/\Omega_n^2$. On resonance in vacuum the bare atomic excitation transfers with amplitude $-i$ at $\pi/(2g)$ for $g>0$. The vacuum, uncoupled atom and truncated Fock edge checks agree with the exact block structure. In particular, for initial $|e,n\rangle$, keeping only $n+1$ cavity levels removes its transfer partner. [Closed-system theory](THEORY.md) · [Closed validation data](../results/validation.json)

The open model uses $L_c=\sqrt\kappa\,a$ and $L_a=\sqrt\gamma\,\sigma_-$. At equal rates of $\Gamma$, the one-excitation block has closed dynamics multiplied in population by $e^{-\Gamma t}$. At $g=0$ the cavity stays empty and the atom decays exponentially at $\gamma$. At $|\kappa-\gamma|=4|g|$ on resonance with $g\ne0$, the repeated-pole photon probability is $g^2t^2e^{-(\kappa+\gamma)t/2}$. At zero coupling the analytical resonant-regime helper now returns zero population and the earliest tied peak time of zero. Its standard regenerated JSON, CSV and PNG were byte-identical to the archived files. [Open-system theory](OPEN_THEORY.md) · [Damping diagnostics](../results/open_atom_photon/regimes.json)

### Independent optimization check

The audit used a $2\times2$ no-jump amplitude matrix from the Hamiltonian and uncoupled decay rates. A SciPy matrix exponential and adaptive flux quadrature provided a check separate from the project's augmented density generator. The peak intracavity probabilities were evaluated at the analytic first resonant maximum, clipped in time to the observation window, and checked over a grid with cavity rate spacing $0.01g_{\rm ref}$. Direct scalar optimization of the quadrature on the scanned interval produced the results below. Rounded rates reflect that two optimizers applied to the same flat maxima can differ in the last digits despite agreeing on yield to about $3\times10^{-14}$ in these checks. [Extraction data](../results/open_atom_photon/summary.json)

| Objective at $g/g_{\rm ref}=1$, $\Delta=0$, $\gamma/g_{\rm ref}=0.4$ | Maximizing $\kappa/g_{\rm ref}$ on $[0,6]$ | Objective value |
| --- | ---: | ---: |
| Peak intracavity population in $0\le\tau\le8$ | 0 | 0.744079 |
| Cavity-channel yield at $\tau=1$ | 3.91995 | 0.275081 |
| Cavity-channel yield at $\tau=2$ | 2.36515 | 0.606505 |
| Cavity-channel yield at $\tau=4$ | 2.31525 | 0.687291 |
| Cavity-channel yield at $\tau=8$ | 2.00758 | 0.694342 |
| Infinite-window cavity-channel yield | 2 exactly | 0.694444 |

For fixed $\gamma>0$, $g\ne0$ and $\Delta=0$, the inverse eventual yield is $1+\gamma/\kappa+\gamma(\kappa+\gamma)/(4g^2)$, so its minimum occurs at $\kappa=2|g|$. At the finite-window yield optimum the peak intracavity probability is only 0.22684. At the population optimum the cavity channel is closed. The cumulative channel yield is a jump probability for a single excitation. A useful collected photon further depends on the useful output port fraction and collection efficiencies in a specified mode. State transfer into a propagating photonic qubit also requires preserving the relative vacuum–photon amplitude of that field mode. [Open-system theory](OPEN_THEORY.md) · [Goto et al. (2019)](https://link.aps.org/accepted/10.1103/PhysRevA.99.053843)

The reduced intracavity channel has transfer amplitude $c_c$. Its phase-compensated unconditional Haar-mean overlap is $1/2+|c_c|/3+|c_c|^2/6$. The conditional quantity is the overlap after ideal monitoring of both channels and selection of no-jump events. It is weighted by the input-dependent probability of that event for the reported accepted-input average. At balanced rates $\kappa/g_{\rm ref}=\gamma/g_{\rm ref}=0.25$, the unconditional mean is 0.89036 and the accepted mean is 0.98999 at mean success probability 0.84828. The tests reconstruct both overlaps via partial traces of full density matrices. They also verify the normalized no-jump state from a direct matrix exponential. [Fidelity data](../results/open_atom_photon/fidelity_summary.json) · [Fidelity tests](../tests/test_fidelity.py)

### Validation evidence and limits

| Check from reproduced validators | Largest observed error or minimum |
| --- | ---: |
| Closed analytic transfer and dressed energy, absolute errors | $1.50\times10^{-15}$ and $2.22\times10^{-16}$ |
| Closed QuTiP vs spectral atomic population | $5.73\times10^{-10}$ |
| Closed tight DOP853 vs spectral atomic population | $2.77\times10^{-11}$ |
| Open QuTiP vs DOP853 density element | $1.42\times10^{-11}$ |
| Open reduced vs DOP853 density element | $1.08\times10^{-11}$ |
| Open two vs five cavity Fock levels, population | $1.73\times10^{-11}$ |
| Open trace, Hermiticity and jump balance errors | $8.88\times10^{-16}$, $0$, $6.66\times10^{-16}$ |
| Open minimum density eigenvalue | $-3.57\times10^{-12}$ |
| Infinite-window branching vs full integration | $4.66\times10^{-15}$ |

The fresh validators passed 11 of 11 closed checks and 9 of 9 open checks. The open tolerance sweep reduced the density error from $1.03\times10^{-6}$ to $1.11\times10^{-11}$ as relative tolerance tightened from $10^{-6}$ to $10^{-11}$. The $5\times10^{-9}$ comparison and $5\times10^{-11}$ open physicality limits allow integration error and are far below the resolved scientific differences. Small negative eigenvalues remain visible in the validation data. Trace and algebra checks are necessary but insufficient for validating the model. The independently assembled QuTiP operators, explicit sector formulas and distinct amplitude, density and quadrature paths help detect assumptions an internal comparison could share. [Closed validation data](../results/validation.json) · [Open validation data](../results/open_atom_photon/validation.json)

Estimating collection for a specific apparatus would require output coupling, collection-mode overlap and atomic transition data. The passive single-mode model describes occupation and channel emission under its stated parameters.

## Module B · Collective emission and protection

In the shared channel, $J_-=s_1+s_2$ maps the normalized symmetric state to $\sqrt2|gg\rangle$ and annihilates the antisymmetric state. Its bright population decays at $2\Gamma$ for single-site rate $\Gamma$. At equal couplings the partial-correlation eigenvalues are $\Gamma(1\pm\eta)$, which are nonnegative for the specified $|\eta|\le1$. Applying unequal site weights by a matrix congruence preserves positive semidefiniteness, and independent loss adds a positive diagonal matrix. At equal couplings and with independent loss $\gamma_i$, a localized excitation starts with equal bright and dark populations that decay at $\Gamma(1\pm\eta)+\gamma_i$. The integrated emission balance counts radiative jumps and leaves out pure dephasing. Each radiative jump removes one excitation, so the integrated intensity is an expected count and becomes an emission probability only in the one-excitation studies. [Collective theory](COLLECTIVE_THEORY.md) · [Dicke (1954)](https://doi.org/10.1103/PhysRev.93.99) · [Lehmberg (1970)](https://doi.org/10.1103/PhysRevA.2.883)

The static mismatch couples $B$ and $D$ with Hamiltonian matrix element $\delta/2$. For $|\delta|<\Gamma_B/2$ the slow population exponent is $\Gamma_B/2-\sqrt{(\Gamma_B/2)^2-\delta^2}$, which approaches $\delta^2/\Gamma_B$ at weak mixing. For $\Gamma_B/\Gamma_{\rm ref}=2$, the 5% relative-error boundary is $|\delta|/\Gamma_{\rm ref}=\sqrt{0.19}\approx0.436$. The largest sampled point within that boundary is 0.423. The approximation underestimates the rate by 36% at 0.96. The fit to total survival in its selected late-time window agrees with the analytical pole within $4.85\times10^{-8}$ relative error. Both checks concern a population rate. A first $1/e$ crossing of the dark projector and dephasing of a specific off-diagonal matrix element are distinct diagnostics. [Leakage scan](../results/collective/data/dark_leakage_rates.csv)

Static imbalance at $\epsilon=0.8$ rotates the exact dark vector. The retained excitation approaches $1/(1+\epsilon^2)=0.60976$, the original dark-target survival approaches $1/(1+\epsilon^2)^2=0.37180$, and this projector remains above $1/e$ throughout the relaxation. Dephasing transfers population between bright and dark components while conserving total excitation for the dephasing step. Independent loss removes excitation directly from both. These cases use distinct perturbation scales. Their values describe the chosen examples and cannot determine a universal ordering of mechanisms. [Robustness data](../results/collective/robustness.json)

### Independent release and finite-size checks

For the pulse of mismatch $\delta/\Gamma_{\rm ref}=1$ and width 3 beginning at $\tau=4$, the bright survival during the pulse is $u^2e^{-u}/4$ for elapsed time $u$ in ideal storage. After switching off the mismatch, it decays at rate $2\Gamma_{\rm ref}$. The local channel multiplies the surviving excitation block by $e^{-\gamma_i t}$ for the whole run, including the initial hold. The check integrates the closed-form fluxes on both sides of the switch. The shared yield by $\tau=12$ is 0.68882574 with ideal storage and 0.47824333 with $\gamma_i/\Gamma_{\rm ref}=0.06$, when 0.78662786 survives at the trigger. Applying the general two-pole solution to all 51 mismatch amplitudes reproduced the sampled yield optima for three trigger times at each loss setting. At $\tau_{\rm on}=4$ with local loss 0.06 the maximum was 0.71571 at mismatch 1.85. Increasing mismatch to 2.5 raised the peak flux from 0.40353 to 0.53854 in reference units while reducing the deadline yield to 0.69176. [Scheduled-release data](../results/collective/release.json) · [Release scan](../results/collective/data/dark_release_scan.csv)

The symmetry calculation gives the collective rung rate $\Gamma k(N-k+1)$. An independent check exponentiated the finite transition matrix at each $N$ and located the peaks from zeros of the intensity derivative, reproducing the DOP853 peaks for $N=2$ through 8. From full inversion at $N=8$, the collective peak is $15.25181656\,\Gamma_{\rm ref}$ at $\tau=0.22787722$. The independent peak is $8\,\Gamma_{\rm ref}$ at $\tau=0$. The initial four-excitation symmetric rung at $N=8$ saturates the algebraic upper limit $20\,\Gamma_{\rm ref}$. The $N=8$ localized case overlaps the symmetric W state with probability $1/8$ and traps the remaining $7/8$ under ideal collective loss. A finite-size intensity peak and an exact upper bound on rung rates carry different information about the dynamical scaling. [Dicke data](../results/collective/dicke_summary.json)

| Check | Largest observed error or minimum |
| --- | ---: |
| Two-emitter density vs independently assembled QuTiP | $2.75\times10^{-12}$ |
| Two-emitter population and emission vs analytical solutions | $3.01\times10^{-12}$ |
| Two-emitter trace, Hermiticity and count balance | $8.88\times10^{-16}$, $1.11\times10^{-16}$, $1.33\times10^{-15}$ |
| Two-emitter minimum density eigenvalue | $-5.34\times10^{-17}$ |
| Reduced robustness vs full density | $1.64\times10^{-11}$ |
| Piecewise release vs full density | $1.24\times10^{-12}$ |
| Dicke rung population, intensity and count vs tensor product, $N=2$–4 | $3.86\times10^{-11}$, $1.15\times10^{-10}$, $3.86\times10^{-11}$ |
| Dicke minimum interpolated rung probability | $-4.37\times10^{-12}$ |

The full and reduced Dicke paths share SciPy's integrator family. They independently construct the propagators and observables, with a closed-form check at $N=2$ and an independent-loss binomial reference. The independently built two-emitter QuTiP model tests the master equation and correlated decay matrix. The unchanged full tensor benchmark limit of $5\times10^{-9}$ and probability limit of $5\times10^{-11}$ are well below the resolved physical differences. Tightening the Dicke integration moves peak flux by at most $1.13\times10^{-13}$. The small negative interpolated probability is retained in the data. [Module B validation](../results/collective/validation.json) · [Dicke validation](../results/collective/dicke_summary.json)

The scheduled-release example involves one stored excitation. A study of photon cascades would require multiple excitations and event-level evidence such as conditional photon statistics. [Cardenas-Lopez et al. (2023)](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.131.033605)
