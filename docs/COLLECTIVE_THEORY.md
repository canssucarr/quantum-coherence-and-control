# Collective emission and dark states

Two identical emitters can radiate into the same surroundings. If the photon carries no information about which emitter emitted it, the two emission amplitudes add. Equal amplitudes with the same sign add constructively. Equal amplitudes with opposite signs cancel. A change in relative frequency, bath coupling or phase can spoil that cancellation. A separate local radiation channel can remove the excitation even when the shared channel stays dark.

## Basis and decay channels

Use the order $(|gg\rangle,|ge\rangle,|eg\rangle,|ee\rangle)$, with the first letter referring to emitter 1. Set $s_1=|g\rangle\langle e|\otimes I$, $s_2=I\otimes|g\rangle\langle e|$, $n_j=s_j^\dagger s_j$, and $N_e=n_1+n_2$. The symmetric and antisymmetric one-excitation states are

```math
|B\rangle=(|eg\rangle+|ge\rangle)/\sqrt2,\qquad
|D\rangle=(|eg\rangle-|ge\rangle)/\sqrt2.
```

Acting with $J_-=s_1+s_2$ gives $J_-|B\rangle=\sqrt2|gg\rangle$, $J_-|D\rangle=0$, and $J_-|ee\rangle=\sqrt2|B\rangle$. The ideal shared jump $L=\sqrt{\Gamma}\,J_-$ therefore radiates from $|B\rangle$ at rate $2\Gamma$. Each local jump $\sqrt{\gamma_i}s_j$ can remove part of $|D\rangle$ because the probabilities for separate bath outcomes add. [Dicke, Phys. Rev. 93, 99 (1954)](https://doi.org/10.1103/PhysRev.93.99) · [Lehmberg, Phys. Rev. A 2, 889 (1970)](https://doi.org/10.1103/PhysRevA.2.889)

For equal site couplings, the shared bath has the decay matrix $\Gamma\bigl(\begin{smallmatrix}1&\eta\\\eta&1\end{smallmatrix}\bigr)$. Its eigenvalues are $\Gamma(1\pm\eta)$. Requiring $|\eta|\le1$ makes both nonnegative, so the corresponding even and odd jumps are a completely positive Lindblad construction. Unequal amplitudes multiply this matrix on the left and right by $\operatorname{diag}(w_1,w_2)$, with $w_{1,2}=(1\pm\epsilon)/\sqrt{1+\epsilon^2}$. This keeps the shared trace fixed. Adding $\gamma_i I$ gives independent decay. With $\epsilon=0$ and no other perturbation, the bright and dark decay rates are $\Gamma_{B,D}=\Gamma(1\pm\eta)+\gamma_i$. The localized input $|eg\rangle=(|B\rangle+|D\rangle)/\sqrt2$ then has $P_{B,D}=e^{-\Gamma_{B,D}t}/2$ and $\rho_{BD}=e^{-(\Gamma_B+\Gamma_D)t/2}/2$.

## Dynamics and accounting

The code uses the shared [Lindblad solver](OPEN_THEORY.md) with $h=\delta(n_1-n_2)/2$ in angular frequency units. Here $\delta$ is the site frequency difference. Rates and frequencies are divided by a fixed reference single-emitter rate $\Gamma_{\rm ref}$, $\tau=\Gamma_{\rm ref}t$, and plotted intensity is $I/\Gamma_{\rm ref}$. With local dephasing $L_{\phi,j}=\sqrt{\phi/2}(I-2n_j)$, a single atom's optical coherence decays at rate $\phi$ from this term and the site coherence $\rho_{eg,ge}$ decays at rate $2\phi$ from the two terms together. Dephasing itself has no radiative count. The rotating-frame mismatch and phase noise preserve $N_e$. For all radiative jumps $[N_e,L]=-L$, so

```math
I(t)=\sum_{\mathrm{radiative}\ L}\operatorname{Tr}(L^\dagger L\rho(t)),\qquad
\langle N_e(t)\rangle+\int_0^t I(t')\,dt'=\langle N_e(0)\rangle.
```

The integrated flux is an expected count for multiple excitations. For at most one excitation it is an emission probability. The model assumes an undriven system, Markovian baths, zero thermal excitation, and prescribed real decay correlations. It omits propagation, spatially varying phases, and bath-induced coherent exchange. The chosen decay matrix is a model input, not a fit to an array geometry. [Lindblad, Commun. Math. Phys. 48, 119 (1976)](https://doi.org/10.1007/BF01608499) · [Lehmberg, Phys. Rev. A 2, 883 (1970)](https://doi.org/10.1103/PhysRevA.2.883)

## Different ways to spoil protection

With ideal collective decay and static mismatch, the no-jump equations in the bright–dark basis are $\dot b=-\Gamma_B b/2-i\delta d/2$ and $\dot d=-i\delta b/2$. Setting $\dot b\approx0$ on the slow time scale gives $b\approx-i\delta d/\Gamma_B$ and $P_D\propto\exp[-(\delta^2/\Gamma_B)t]$. The exact late-time population rate below critical mixing is $\Gamma_B/2-\sqrt{(\Gamma_B/2)^2-\delta^2}$. Near $|\delta|=\Gamma_B/2$ the modes coalesce. Above it both amplitude modes have the same decay exponent and oscillate, so a single-exponential fit is inappropriate. This is a population rate; an amplitude exponent has a factor of two difference.

Local dephasing converts population between $B$ and $D$ at rate $\phi$, with bright population then lost radiatively. In the ideal shared bath the rate equations give a slow population exponent $\Gamma_B/2+\phi-\sqrt{(\Gamma_B/2)^2+\phi^2}$, linear in $\phi$ to leading order. Independent loss takes population directly out of $D$ at rate $\gamma_i$ with no intermediate bright occupation. With static coupling imbalance alone and $\eta=1$, the exact dark vector rotates to $(w_2|eg\rangle-w_1|ge\rangle)/\sqrt2$. The nominal dark input retains total excitation $1/(1+\epsilon^2)$ at late times, but its overlap probability with the original target tends to $1/(1+\epsilon^2)^2$. A plateau can produce no finite first $1/e$ crossing. These cases distinguish target-state survival, excitation survival, and the decay of a selected off-diagonal coherence. [Lidar, Chuang and Whaley, Phys. Rev. Lett. 81, 2594 (1998)](https://doi.org/10.1103/PhysRevLett.81.2594) · [Bacon, Lidar and Whaley, Phys. Rev. A 60, 1944 (1999)](https://doi.org/10.1103/PhysRevA.60.1944)

## Finite ensembles and controlled release

In the symmetric Dicke state $|D_k^N\rangle$, exactly $k$ excitations are distributed uniformly. Each $(k-1)$-excitation configuration has $N-k+1$ predecessors under $J_-$, giving $J_-|D_k^N\rangle=\sqrt{k(N-k+1)}|D_{k-1}^N\rangle$. In a single ideal shared bath, symmetric preparations remain in the $N+1$ dimensional ladder. The level probabilities follow $\dot p_k=R_{k+1}p_{k+1}-R_kp_k$ with $R_k=\Gamma k(N-k+1)$ and $I=\sum_k R_kp_k$. For independent loss, $R_k=\Gamma k$ gives the total excitation-number distribution without assuming the density matrix lies in the symmetric spin sector. A localized excitation overlaps the symmetric one-excitation rung with probability $1/N$. Under ideal collective loss the remaining $1-1/N$ is trapped. Site-dependent terms can couple spin sectors, so the symmetric ladder generally ceases to be closed. [Dicke (1954)](https://doi.org/10.1103/PhysRev.93.99) · [Masson and Asenjo-Garcia (2022)](https://doi.org/10.1038/s41467-022-29805-4)

The ladder was evaluated for $2\le N\le8$, with full tensor-product comparisons through $N=4$. The exact largest rung rate is $\Gamma\lfloor(N+1)^2/4\rfloor$. The peak from full inversion averages rates across occupied rungs as the ensemble decays, so finite-size peak values alone cannot determine an asymptotic scaling law.

A rectangular site-frequency difference temporarily mixes the stored dark excitation into the bright mode. Switching time sets the storage interval. Pulse amplitude and duration determine how much excitation can radiate and how much remains trapped when symmetry is restored. The pulse protocol starts with at most one excitation, so it can generate at most one emission and cannot establish a many-photon cascade.

The examples compare distinct ways of degrading protection at specified parameter values. Comparing physical sensitivities would require specifying a common perturbation budget, a target observable and an observation timescale. A first $1/e$ crossing depends on the selected population and can fall outside the observation window. An exponential population time constant is the inverse of a verified late-time decay rate.
