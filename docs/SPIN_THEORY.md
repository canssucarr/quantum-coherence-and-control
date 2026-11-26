# Spin control and Ramsey field estimation

A spin in a magnetic field behaves like a clock. A short pulse tips the spin away from the field axis, and the spin then accumulates phase at a field-dependent rate. A second pulse converts that phase into an excited-state probability. Each ideal single-spin measurement gives one bit. Repeating the sequence lets us estimate the probability and infer the field. Waiting longer gives the spin more time to accumulate phase, but noise can reduce the visibility of that phase.

## Spin, fields and the rotating frame

The basis is $|0\rangle=(1,0)^T$ and $|1\rangle=(0,1)^T$, with $Z=\operatorname{diag}(1,-1)$. The Pauli matrices satisfy $XY=iZ$ and $X^2=Y^2=Z^2=I$. The spin operator is $\mathbf S=\hbar\boldsymbol\sigma/2$, the magnetic moment is $\boldsymbol\mu=\gamma\mathbf S$, and $H=-\boldsymbol\mu\cdot\mathbf B$. For positive proton $\gamma$ and a positive static field $B$ along $z$, $H/\hbar=-\gamma BZ/2$ and $|0\rangle$ is the lower-energy state. $r_x+ir_y$ rotates as $e^{-i\gamma Bt}$. The Bloch vector is $r_j=\operatorname{Tr}(\sigma_j\rho)$ with $|\mathbf r|=1$ for a pure state. A field along $z$ changes the transverse phase and leaves $r_z$ invariant.

The simulation uses ms, rad/ms, and $\mu$T. The bare proton constant is $\gamma=2\pi\times0.042577478461$ rad/(ms $\mu$T). Divide angular frequency by $2\pi$ to get cycles/ms. For carrier $\omega_d=\gamma B_{\rm ref}$, define the estimated offset $b=B_{\rm ref}-B$ and $\Delta=\omega_d-\gamma B=\gamma b$. This sign convention distinguishes the inferred offset from the absolute field. [2022 CODATA proton gyromagnetic ratio](https://www.physics.nist.gov/cgi-bin/cuu/Value?gammapbar)

Using $|\psi_{\rm rot}\rangle=e^{-i\omega_dtZ/2}|\psi_{\rm lab}\rangle$, and retaining the co-rotating drive, gives

```math
H_{\rm rot}/\hbar=\tfrac12[\Delta Z+\Omega(\cos\varphi\,X+\sin\varphi\,Y)].
```

Here $\Omega$ is the Rabi angular frequency, equal to $|\gamma|B_1$ for a circular co-rotating field of magnitude $B_1$. A linearly oscillating field contributes half its peak amplitude to that component. The chosen pulse phase absorbs the sign of the transverse Zeeman coupling. The rotating-wave approximation requires the omitted counter-rotating term to oscillate rapidly compared with the relevant drive and detuning scales. [Rabi (1937)](https://doi.org/10.1103/PhysRev.51.652)

On resonance a pulse of duration $t_p$ rotates by $\theta=\Omega t_p$. For initial $|0\rangle$, squaring the off-diagonal element of the constant-Hamiltonian propagator gives

```math
P_1(t)=\frac{\Omega^2}{\Omega^2+\Delta^2}\sin^2\!\left(\frac{t}{2}\sqrt{\Omega^2+\Delta^2}\right).
```

A $\pi$ pulse inverts the population. A $+x$ $\pi/2$ pulse prepares Bloch vector $-\hat y$. A state fidelity evaluates a specified target overlap. A unitary gate fidelity averages that overlap over pure input states and equals $(|\operatorname{Tr}(U_{\rm target}^\dagger U)|^2+2)/6$ for dimension two. Six Pauli-axis inputs reproduce the Haar average for a qubit channel because their first and second Bloch-vector moments match the sphere.

## Relaxation and sequence measurements

With jumps $|0\rangle\langle1|/\sqrt{T_1}$ and $Z/\sqrt{2T_\phi}$, excited population decays at $1/T_1$ and transverse coherence at $1/T_2=1/(2T_1)+1/T_\phi$. Equivalently $\dot{\mathbf r}=\boldsymbol\omega\times\mathbf r-(r_x/T_2,r_y/T_2,(r_z-1)/T_1)$. This relaxation assumes a polarized equilibrium. Conventional liquid-state NMR often measures ensemble induction at finite temperature. The present measurements use an ideal projective-readout model with no receiver chain. [Bloch (1946)](https://doi.org/10.1103/PhysRev.70.460)

A Gaussian static frequency offset with standard deviation $\sigma_\Delta$ multiplies free-induction coherence by $e^{-\sigma_\Delta^2t^2/2}$. Its Gaussian-only $1/e$ time is $\sqrt2/\sigma_\Delta$. With Markovian decay as well, the combined $1/e$ time solves $t/T_2+\sigma_\Delta^2t^2/2=1$. These conventions distinguish the observed ensemble $T_2^*$ from intrinsic $T_2$.

Two $\pi/2$ pulses applied to $|0\rangle$, first around $+x$ and then around the phase-$\varphi$ axis, give

```math
p_1=\frac{1+C(t)\cos(\Delta t-\varphi)}2,
\qquad C(t)=C_0 e^{-t/T_2}
```

for ideal instantaneous pulses and exponential transverse decay. The first pulse gives $-\hat y$, and the free precession rotates it before the second pulse maps its in-plane projection to $z$. Finite pulses experience detuning and relaxation during the drive. In an ideal Hahn sequence, an instantaneous $\pi$ pulse at mid-time flips the sign of the accumulated quasistatic phase in the toggling frame. The final ensemble signal still has attenuation $e^{-t/T_2}$ from Markovian noise. Finite or imperfect refocusing can leave residual dependence on the static offset. [Ramsey (1950)](https://doi.org/10.1103/PhysRev.78.695) · [Hahn (1950)](https://doi.org/10.1103/PhysRev.80.580)

## Statistical inference

For setting $j$, generate $K_j\sim\operatorname{Binomial}(n_j,p_j(b))$, independently across settings given the model. The log-likelihood up to a data-only constant is

```math
\ell(b)=\sum_j[K_j\log p_j(b)+(n_j-K_j)\log(1-p_j(b))].
```

Maximize over the stated field interval. One cosine setting can have identical probabilities at several fields. A cosine and sine quadrature pair determines phase modulo $2\pi$. If the shortest interrogation spans less than $2\pi$ over the search interval, those two probabilities identify a unique noise-free offset on that interval. Finite counts can still produce several likelihood peaks. A likelihood-ratio confidence set includes fields with $2(\ell_{\max}-\ell(b))$ below the stated cutoff. Its nominal confidence level refers to repeated-experiment coverage under the model. Wilks' asymptotic cutoff need not give exact coverage with small samples, boundaries, aliases, or a wrong contrast model. [Wilks (1938)](https://doi.org/10.1214/aoms/1177732360)

Taking the expected squared score gives measurement-specific classical Fisher information

```math
\mathcal I(b)=\sum_j n_j\frac{[p'_j(b)]^2}{p_j(b)[1-p_j(b)]}.
```

It predicts a local variance lower bound $1/\mathcal I$ under regularity and unbiasedness conditions. Bias and branch switching can alter the comparison, and RMSE includes squared bias. Quantum Fisher information would optimize over measurements on the state. Here the readout settings are specified. Report precision as repeat-to-repeat standard deviation, accuracy through bias or RMSE, and time-normalized sensitivity as field uncertainty times the square root of acquisition time under a declared resource model. [Braunstein and Caves (1994)](https://doi.org/10.1103/PhysRevLett.72.3439)

## Interrogation time and budget

At a known local quadrature $p=1/2$, the per-shot information is $(\gamma C_0)^2t^2e^{-2t/T_2}$. For fixed shots, differentiation gives $t_*=T_2$. For a long fixed clock time with cycle duration $t+d$, maximize $t^2e^{-2t/T_2}/(t+d)$. Solving $2/t-2/T_2-1/(t+d)=0$ gives

```math
t_* = \frac{T_2-2d+\sqrt{(T_2-2d)^2+16dT_2}}4 .
```

For $d=0$, $t_*=T_2/2$. Overhead makes very short interrogations less attractive. With no decoherence, the continuous objective grows over the chosen interrogation range. Integral shot counts can move the optimum off the time cap. This is a local design analysis at a calibrated phase and with known contrast. A global field estimate still needs shorter and complementary settings to resolve the fringe.

Jiang and colleagues used periodically driven xenon-129 spins to amplify a magnetic signal. The species, detection mechanism and signal amplification in that experiment differ from the synthetic proton-referenced Ramsey model here. [Jiang et al., *Floquet Spin Amplification* (2022)](https://doi.org/10.1103/PhysRevLett.128.233201)
