# Atom–photon excitation exchange

## Research question

How do the coupling and frequency mismatch of a single emitter and cavity mode set the amount and timing of excitation transfer in the absence of environmental loss? The closed model gives a reference for later runs in which photons escape the cavity or the emitter decays into other modes.

## Physical picture

Start with an excited atom in an empty cavity. The atom can lower its energy by creating one cavity photon. The same interaction lets the atom absorb that photon, so a well-isolated atom and cavity exchange the excitation back and forth. This is vacuum Rabi oscillation. The vacuum provides the initial photon number $n=0$, and the energy initially resides in the atom. At resonance, the atom and photon can each carry the whole excitation at different times. A frequency mismatch decreases the largest achievable transfer probability, even while it increases the oscillation frequency.

## Model and conventions

| Quantity | Meaning |
| --- | --- |
| $\omega_a$, $\omega_c$ | Atomic transition and cavity angular frequencies |
| $\Delta=\omega_a-\omega_c$ | Detuning, positive when the atomic transition is above the cavity frequency |
| $g$ | Real emitter–mode coupling in angular-frequency units |
| $g_{\rm ref}>0$ | Fixed reference coupling shared across the study |
| $\tau=g_{\rm ref}t$ | Dimensionless time |
| $n$ | Photon number of the starting cavity Fock state |
| $D$ | Cavity Hilbert-space dimension, retaining photon numbers $0,\ldots,D-1$ |
| $N$ | Total excitation-number operator |
| $\Omega_n$ | Angular frequency of population oscillations in excitation sector $n+1$ |

The conversion to ordinary frequency is $f=\omega/(2\pi)$, with $f$ in hertz when $\omega$ is expressed in radians per second. Computations rescale angular frequencies by $g_{\rm ref}$ and time by $1/g_{\rm ref}$. The fixed scale allows $g=0$ and comparisons across different couplings.

The ordered atomic basis is $(|g\rangle,|e\rangle)$, with $|g\rangle$ the ground state and $|e\rangle$ the excited state. The lowering operator is $\sigma_-=|g\rangle\langle e|$, its adjoint is $\sigma_+$, and $P_e=\sigma_+\sigma_-=|e\rangle\langle e|$. The field states $|n\rangle$ are eigenstates of photon number. Ladder operators act as

```math
a|n\rangle=\sqrt n\,|n-1\rangle,\quad a|0\rangle=0,\quad
a^\dagger|n\rangle=\sqrt{n+1}\,|n+1\rangle.
```

In a finite basis the creation operator is projected back into the retained subspace, so $a^\dagger|D-1\rangle=0$ in the matrices. The joint ordering is atom first, $|s,n\rangle=|s\rangle\otimes|n\rangle$. With the zero of energy chosen at $|g,0\rangle$, the laboratory-frame Hamiltonian in angular-frequency units is

```math
\frac{H_{\rm lab}}{\hbar}=\omega_a P_e\otimes I_D+\omega_c I_2\otimes a^\dagger a
 +g(\sigma_-\otimes a^\dagger+\sigma_+\otimes a).
```

The interaction keeps emission and absorption terms that exchange one atomic excitation for one photon. In the interaction picture of the uncoupled system, these terms oscillate at the difference of the bare frequencies, whereas the omitted counter-rotating terms oscillate at their sum. Near resonance with $|g|\sqrt{n+1}\ll\omega_a+\omega_c$, neglecting the rapidly rotating terms is the rotating-wave approximation. The first calculations use one mode and one two-level emitter with no external drive or loss. [Jaynes and Cummings, *Proceedings of the IEEE* 51, 89–109 (1963)](https://doi.org/10.1109/PROC.1963.1664)

## Excitation conservation and the rotating frame

The total excitation is

```math
N=P_e\otimes I_D+I_2\otimes a^\dagger a.
```

Since $[P_e,\sigma_-]=-\sigma_-$ and $[a^\dagger a,a^\dagger]=a^\dagger$, the two contributions to $[N,\sigma_-\otimes a^\dagger]$ cancel. The adjoint term commutes with $N$ by the same argument. Consequently $[N,H_{\rm lab}]=0$, and the state stays within its initially occupied excitation sectors. Use the transformation $|\psi(t)\rangle=e^{i\omega_c tN}|\psi_{\rm lab}(t)\rangle$ to obtain

```math
h=\frac{H_{\rm rot}}{\hbar}=\frac{H_{\rm lab}}{\hbar}-\omega_c N
 =\Delta P_e\otimes I_D+g(\sigma_-\otimes a^\dagger+\sigma_+\otimes a).
```

Populations measured in the bare basis are unchanged by the frame transformation. Within one sector the transformation contributes a single global phase. Between sectors, it changes the relative phase according to their excitation numbers. The simulator uses the dimensionless Schrödinger equation $i\,d|\psi\rangle/d\tau=(h/g_{\rm ref})|\psi\rangle$.

For initial state $|e,n\rangle$, the active sector contains $|e,n\rangle$ and $|g,n+1\rangle$ if $D\ge n+2$. In that order the block matrix is

```math
h_n=\begin{pmatrix}\Delta&g\sqrt{n+1}\\g\sqrt{n+1}&0\end{pmatrix}
   =\frac{\Delta}{2}I_2+M_n,\qquad
M_n=\begin{pmatrix}\Delta/2&g\sqrt{n+1}\\g\sqrt{n+1}&-\Delta/2\end{pmatrix}.
```

The vacuum ground state $|g,0\rangle$ is stationary. The truncated basis also contains an isolated $|e,D-1\rangle$ at its upper boundary because its emission partner was removed. Thus $D=2$ suffices exactly for $|e,0\rangle$, and comparing larger bases tests the predicted cutoff independence. A physical state with higher photon numbers requires its own cutoff study.

## Transfer probability and dressed levels

Write $g_n=g\sqrt{n+1}$ and $\Omega_n=\sqrt{\Delta^2+4g_n^2}$. Because $M_n^2=(\Omega_n^2/4)I_2$, even and odd powers in the matrix exponential give

```math
e^{-i h_n t}=e^{-i\Delta t/2}\left[\cos\frac{\Omega_n t}{2}\,I_2
-\frac{2iM_n}{\Omega_n}\sin\frac{\Omega_n t}{2}\right].
```

If $\Omega_n=0$, then $h_n=0$ and the propagator is the identity. Starting in $|e,n\rangle$, the probability for $|g,n+1\rangle$ is

```math
P_{g,n+1}(t)=\frac{4g^2(n+1)}{\Omega_n^2}\sin^2\frac{\Omega_n t}{2},\qquad
P_{e,n}(t)=1-P_{g,n+1}(t).
```

For a nonzero coupling, the first transfer maximum occurs at $t_* =\pi/\Omega_n$ with height $4g_n^2/\Omega_n^2$. For zero coupling the transfer is identically zero, so there is no distinct first peak. On resonance with $n=0$, $P_{g,1}=\sin^2(gt)$ and complete transfer first occurs at $t_* =\pi/(2|g|)$. The angular frequency of the population oscillation is $2|g|$, since $\sin^2(gt)=[1-\cos(2gt)]/2$. The expectation values obey $\langle P_e\rangle+\langle a^\dagger a\rangle=1$ in this vacuum exchange sector.

For a target peak probability $p\in(0,1]$ in the vacuum exchange sector, solving $4g^2/(\Delta^2+4g^2)\ge p$ gives $|\Delta|\le 2|g|\sqrt{(1-p)/p}$. For example, the closed model predicts at least 90% transfer when $|\Delta|\le 2|g|/3$ and the system can evolve until its first peak. This condition gives a reference for interpreting the peak-transfer contours as coupling varies.

The dressed states are eigenstates of $h_n$. Its two eigenvalues in the rotating frame are

```math
E_\pm/\hbar=\tfrac12(\Delta\pm\Omega_n).
```

At $\Delta=0$ and $g\ne 0$, the ordered eigenstates are $[|e,n\rangle\pm\operatorname{sgn}(g)|g,n+1\rangle]/\sqrt2$. Their splitting is $2\hbar |g|\sqrt{n+1}$. For nonzero $g_n$, the upper dressed state has weight $(1+\Delta/\Omega_n)/2$ on $|e,n\rangle$, which follows from its spectral projector $(I_2+2M_n/\Omega_n)/2$. For large $|\Delta|$, both eigenstates approach bare states. At resonance the bare lines would cross, and the interaction replaces that crossing with an avoided crossing. Its vertical gap divided by $\hbar$ equals the population oscillation angular frequency because the bare initial state is a superposition of both energy eigenstates.

## Interpreting transfer as a quantum operation

The simulated one-photon probability measures excitation transfer for a fixed initial excited atom. Transfer of an arbitrary atomic qubit also requires preserving the relative phase. At the resonant swap time, the rotating-frame evolution acts as

```math
\alpha |g,0\rangle+\beta|e,0\rangle\;\longmapsto\;
|g\rangle\otimes(\alpha |0\rangle-i\operatorname{sgn}(g)\,\beta|1\rangle).
```

The ideal operation therefore needs a known phase convention or a phase correction to match the conventional photonic qubit $\alpha|0\rangle+\beta|1\rangle$. A later fidelity study can evaluate $\langle\phi|\rho_{\rm out}|\phi\rangle$ for each photonic target $|\phi\rangle$. Population alone cannot supply that quantity for arbitrary superpositions.

## Numerical methods and checks

The full tensor-product Hamiltonian lets the code test the analytical block reduction. The spectral calculation diagonalizes the Hermitian matrix with NumPy, projects the initial state into its eigenbasis, multiplies each coefficient by its eigenphase, and transforms back to the bare basis. This method has finite-precision error and requires no integration timestep. A SciPy DOP853 calculation instead integrates the complex state-vector equation with adaptive timesteps controlled by relative and absolute tolerances. A QuTiP calculation builds the operator algebra independently and integrates the Schrödinger equation using `sesolve`. The analytical solution checks the physics, and the independent code paths check the operator construction and numerical evolution. [SciPy integration reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.solve_ivp.html) · [QuTiP dynamics guide](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-intro.html)

The closed trajectory is unitary in exact arithmetic. Its density matrix $\rho=|\psi\rangle\langle\psi|$ has unit trace, is Hermitian, and is positive semidefinite with $v^\dagger\rho v=|\langle\psi|v\rangle|^2$. These pure-state checks catch numerical and implementation errors and establish a baseline for the open-system work. The validation checks excitation and rotating-frame energy conservation, compares dynamics and eigenvalues with analytic predictions, changes the Fock cutoff, and varies the adaptive solver tolerance. Measured errors and figure captions are in the [initial scientific report](REPORT.md).

## Relation to experiment and later modules

Brune and colleagues measured Rabi oscillations of circular Rydberg atoms in a high-$Q$ cavity in vacuum and small coherent fields. Their measured frequency components followed the photon-number scaling predicted by the quantized coupling. The project figures represent solutions of the ideal Hamiltonian with dimensionless model parameters. [Brune et al., *Physical Review Letters* 76, 1800–1803 (1996)](https://doi.org/10.1103/PhysRevLett.76.1800)

The [open-system extension](OPEN_THEORY.md) uses separate collapse operators $\sqrt\kappa\,a$ and $\sqrt\gamma\,\sigma_-$ to study transfer and emission. Here $\kappa$ and $\gamma$ denote population decay rates of the uncoupled cavity and atom. The excitation-operator method gives a starting point for studying bright and dark collective states. The same two-state Hamiltonian also describes driven spin rotations when a classical control field supplies the coupling.
