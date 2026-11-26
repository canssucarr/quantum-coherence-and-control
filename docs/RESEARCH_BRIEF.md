# Quantum Coherence and Control

**Computational studies of state transfer, collective emission and precision measurement**  
**Cansu Uçar** · Physics and Data Science at Constructor University Bremen  
Independent undergraduate computational project with AI-assisted development

**Motivation.** Quantum control depends on what a system can transfer, preserve or reveal about an unknown parameter. How do coherent interactions, symmetry, loss and measurement constraints change these outcomes?

![Figure 1. Three operational observables. The spin panel shows Monte Carlo coverage with Wilson intervals.](../results/portfolio/research_summary.png)

### Atom–photon transfer and extraction

For a resonant emitter with coupling g and atomic decay 0.4g, the peak intracavity population is 0.744 at zero cavity leakage. Emission through the cavity by dimensionless time 8 peaks at probability 0.694 at leakage rate 2.008g. Collection also depends on the output port and optical mode.

### Dark-state robustness and controlled release

Interference protects one stored excitation in a shared bath. A timed frequency mismatch makes it radiative, giving a shared-channel yield of 68.9% by dimensionless time 12. Local decay at 0.06 times the reference site rate reduces the yield to 47.8%. The protocol can emit at most one photon.

### Spin control and magnetic-field inference

At a simulated 1.65 µT field offset and 1,800 shots, nominal 95% confidence sets cover the true field in 22.4% of trials when 0.393 ms pulses are treated as instantaneous. Accounting for pulse duration in the fit raises coverage to 95.1% on the same data.

**Methods and scope.** Lindblad and Bloch models were checked against analytical limits and separate QuTiP calculations. The inference uses synthetic counts. Single-mode coupling, idealized baths and assumed readout calibration limit how directly the results apply to experiments.

**Project files.** [Integrated report](../output/pdf/research-report.pdf) · [Source code](../src/qcc) · [How to reproduce](REPRODUCIBILITY.md)
