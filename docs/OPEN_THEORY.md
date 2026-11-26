# Atom–photon dynamics with loss

An excited atom can create a cavity photon and later reabsorb it. A photon that escapes the cavity ends that exchange. An atom can also radiate into other modes before the cavity receives its excitation. The two processes both populate the joint ground state $|g,0\rangle$, but they correspond to different environmental outcomes. The intracavity population and the probability of escape through the cavity answer different experimental questions.

## Model and conventions

We retain the atom-first basis $(|g,0\rangle,|g,1\rangle,|e,0\rangle,|e,1\rangle)$ and the cavity rotating-frame Hamiltonian from the [closed model](THEORY.md). With tensor identities implicit, $h=H/\hbar=\Delta P_e+g(\sigma_-a^\dagger+\sigma_+a)$ and $\Delta=\omega_a-\omega_c$. The coupling, detuning, and Hamiltonian entries are angular frequencies. The rates $\kappa$ and $\gamma$ are uncoupled **population** decay rates for one cavity photon and an excited atom, respectively. An uncoupled cavity population decays as $e^{-\kappa t}$ while its field amplitude decays as $e^{-\kappa t/2}$. We divide frequencies and rates by a fixed $g_{\mathrm{ref}}>0$ and use $\tau=g_{\mathrm{ref}}t$. Equations below use $t$ with the corresponding dimensional rates.

The model assumes independent zero-temperature Markovian reservoirs, no drive, one mode and an idealized two-level atom, and the rotating-wave approximation. Predicting an experimental ytterbium interface would require its level structure, motion, drive and measured loss parameters. Pure dephasing and thermal repumping are also outside the present model. With an initial vacuum or one excitation, $D=2$ Fock levels suffice because each jump removes one excitation and the Hamiltonian conserves excitation number.

The master equation and operators are

```math
\dot\rho=-i[h,\rho]+\mathcal D[L_c]\rho+\mathcal D[L_a]\rho,\qquad
\mathcal D[L]\rho=L\rho L^\dagger-\tfrac12\{L^\dagger L,\rho\},\qquad
L_c=\sqrt{\kappa}\,a,\quad L_a=\sqrt{\gamma}\,\sigma_-.
```

Trace preservation follows from cyclicity of the trace for both the commutator and each dissipator. The Lindblad form also preserves positivity in exact arithmetic. Our SciPy implementation integrates matrix elements and any requested integrated fluxes with DOP853, with no renormalization or positivity correction. QuTiP checks independently construct the operators and use `mesolve`. [Lindblad, *Communications in Mathematical Physics* 48, 119–130 (1976)](https://doi.org/10.1007/BF01608499) · [QuTiP master-equation documentation](https://qutip.readthedocs.io/en/qutip-5.3.x/guide/dynamics/dynamics-master.html)

## Exact reduction and count balance

With initial $|e,0\rangle$, the surviving one-excitation block is $cc^\dagger$, where $c=(c_e,c_c)^\mathsf{T}$ and

```math
\dot c=M c,\qquad
M=\begin{pmatrix}
-\gamma/2-i\Delta&-ig\\
-ig&-\kappa/2
\end{pmatrix},\quad c(0)=(1,0)^\mathsf{T}.
```

The loss term $L\rho L^\dagger$ feeds only $|g,0\rangle$. The one-excitation block therefore evolves under $M\rho_1+\rho_1M^\dagger$, which gives $cc^\dagger$ for a pure initial block. This identifies $P_e=|c_e|^2$, $P_c=|c_c|^2$ and $P_{g0}=1-P_e-P_c$. The total atomic ground-state probability is $1-P_e=P_c+P_{g0}$. When $\kappa=\gamma=\Gamma$, $M=-\Gamma I/2-ih_1$, so both populations are exactly their closed counterparts multiplied by $e^{-\Gamma t}$, on or off resonance.

Since $\frac{d}{dt}(P_e+P_c)=-\gamma P_e-\kappa P_c$, the yields satisfy

```math
I_c(T)=\int_0^T\kappa P_c(t)\,dt,\quad
I_a(T)=\int_0^T\gamma P_e(t)\,dt,\quad
P_e(T)+P_c(T)+I_c(T)+I_a(T)=1.
```

At most one emission can occur in this preparation, so these expected counts are probabilities. The reduced solver propagates the real variables $P_e,P_c,\operatorname{Re}\rho_{ec},\operatorname{Im}\rho_{ec},I_c,I_a$ by a matrix exponential to obtain finite-window yields including the critical and zero-loss cases. For the peak search it evaluates $c(t)$ directly from the two poles, using the finite divided-difference limit when they coincide.

## Infinite-window extraction

For $g\ne0$ and $\kappa,\gamma>0$, define $X=\int_0^\infty P_e\,dt$, $Y=\int_0^\infty P_c\,dt$ and $Z=\int_0^\infty\rho_{ec}\,dt$. With $R=(\kappa+\gamma)/2$, the integrated coherence equation gives $(R+i\Delta)Z=ig(X-Y)$. The integrated photon equation gives $\kappa Y=2g\operatorname{Im}Z=W(X-Y)$ with $W=2g^2 R/(R^2+\Delta^2)$. Solving with $\gamma X+\kappa Y=1$ gives

```math
I_c(\infty)=\frac{\kappa W}{\gamma\kappa+(\gamma+\kappa)W}.
```

At resonance this factors into $\kappa/(\kappa+\gamma)$ times $4g^2/(4g^2+\kappa\gamma)$. The first factor rises with $\kappa$. The second falls because increasingly fast cavity leakage suppresses the buildup of intracavity amplitude. Equivalently, the inverse resonant yield is $1+\gamma/\kappa+\gamma(\kappa+\gamma)/(4g^2)$. Its unique minimum for fixed $\gamma>0$ is at $\kappa=2|g|$. This optimum applies to a passively decaying prepared excitation at resonance with freely varied **total** leakage. Finite acquisition, detuning, intrinsic cavity loss and driven preparation alter the optimization. At $\kappa=0$ or $g=0$ the cavity yield vanishes. For $\gamma=0$, $\kappa>0$ and $g\ne0$ the infinite-window yield is one, although the finite-window yield can be small.

For a usable output port of rate $\kappa_{\mathrm{out}}$ among total losses $\kappa$, its yield is $I_c(T)\kappa_{\mathrm{out}}/\kappa$ for constant rates and $\kappa>0$. The probability of a useful collected photon further depends on coupling into the intended spatial and temporal mode and on transmission. Detection efficiency and background count rates affect the measured clicks. A propagating qubit would additionally require defining an output field mode and checking whether it retains the input coherence. [Goto et al., *Physical Review A* 99, 053843 (2019)](https://doi.org/10.1103/PhysRevA.99.053843)

## Oscillatory and overdamped dynamics

On resonance put $r=(\kappa+\gamma)/4$ and $s^2=((\kappa-\gamma)/4)^2-g^2$. The poles are $-r\pm s$, and $c_c=-ig e^{-rt}\sinh(st)/s$. For $s=i\omega$ the kernel becomes $\sin(\omega t)/\omega$ and the first maximum occurs at $t_* = \operatorname{atan2}(\omega,r)/\omega$. If $s=0$, $P_c=g^2t^2e^{-2rt}$ with $t_* = 1/r$. If $s>0$ and $g\ne0$, $t_* = \operatorname{atanh}(s/r)/s$. Thus the critical imbalance is $|\kappa-\gamma|=4|g|$. A high total loss can make oscillations barely visible even on the oscillatory side. Detuning makes the pole discriminant complex in general. The resonant crossover by itself does not specify spectroscopic peak resolution or usable quantum-interface fidelity.

Swapping $\kappa$ and $\gamma$ preserves $r$ and $s^2$ on resonance, hence the entire $P_c(t)$ curve. It changes the cavity flux by the ratio of the two $\kappa$ values. This gives two models with identical intracavity dynamics and different extraction efficiencies.

## Transfer of a superposition

For an atomic input $\alpha|g\rangle+\beta|e\rangle$ and an initially empty cavity, the surviving joint state is $\alpha|g,0\rangle+\beta(c_e|e,0\rangle+c_c|g,1\rangle)$. Jump terms add incoherent vacuum. Taking a partial trace over the atom gives the usual amplitude-damping channel with complex transfer amplitude $c_c$. Apply the fixed cavity phase $e^{-i\arg c_c}$ to the one-photon component at the chosen readout time. With $p=|\beta|^2$, $b=|c_c|$, and $S=|c_e|^2+|c_c|^2$, the resulting unconditioned overlap with the target $\alpha|0\rangle+\beta|1\rangle$ is

```math
F(p)=(1-p)(1-pb^2)+p^2b^2+2p(1-p)b,\qquad
\overline F=\tfrac12+\tfrac b3+\tfrac{b^2}6.
```

The Haar average uses uniform $p$ for pure qubit inputs. With ideal monitoring of **both** baths, conditioning on no jump gives success probability $q(p)=1-p(1-S)$ and conditional fidelity $[F(p)-p(1-p)(1-S)]/q(p)$ when $q>0$. The mean fidelity of accepted inputs weights by $q(p)$, since input states with larger excited components are less likely to survive. Monitoring a single bath gives a different conditional state. Detecting a cavity photon projects the photon-number qubit and cannot serve as an equivalent herald for its vacuum–one-photon superposition. This analysis concerns an intracavity target at a fixed time.
