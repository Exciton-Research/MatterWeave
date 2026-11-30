# Finite-temperature charge-bath validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.charge_bath \
  --lmp /path/to/lmp --out benchmarks/results/charge-bath
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [equations, streams and source differences](../../../docs/charge-bath.md).

[results.json](results.json) retains sixteen source ensemble controls:
two unequal-mass pairs, neutral/nonzero selected sums, two temperatures
and two damping times. Each source control evolves 256 independent
one-dimensional spring oscillators with reduced mass M1+M2. Two sampled
frames retain initial/final coordinates and velocities. Native evaluates
256 stochastic charge trajectories per control at dt=.002 for duration .2,
giving 4096 trajectories and 413696 generated frames. Native endpoint
samples are archived; intermediate native frames are not retained. The
same seed sets are reused across parameter controls, so those controls
are correlated. Independence applies to members within each ensemble.

Both engines are checked against the analytic finite-time oscillator
covariance C(t)=Ceq-exp(A*t)*Ceq*exp(A*t)^T. Reported means and second moments
are whitened with this covariance. Source whitened moment eigenvalues
range from .87739 to .93873; native values range from .91766 to 1.18078.
Largest N*norm(whitened_mean)^2 is 1.83127 for source and .54197 for native.
These are finite-ensemble measurements, rather than exact distribution
identities. Source uses uniform force noise and Verlet staging; native
uses projected Gaussian exponential kicks. Individual random trajectories
are not matched, and these sampled frames are not counted as equal
source/native trajectories.

Sixteen independent reduced scalar recurrences use the same specified
Gaussian draws with a closed one-coordinate oscillator law. Across 1296
frames, largest absolute difference from full native charge integration
is 1.777e-15. Unit checks separately measure a 4000-seed one-kick variance
against T*(1-exp(-2*h/tau))/(M1+M2), validate noise identity by particle ID,
and preserve projected noise at extreme mass and subnormal scales.

Twenty-one exact continuations cover point, sphere and body particles under
NVE, NVT, isotropic, anisotropic, triclinic, selected-axis NPT and independent
nuclear Langevin. A twenty-second embeds the charge bath in an NVE/NVT
protocol, deletes its source JSON, and reproduces the remaining nuclear/
charge phase and pressure exactly. Frames retain charge kinetic energy
without a conserved extended-energy value. Source input, screens, sampled
owner dumps, native samples, analytic targets and normalized diagnostics
are retained. ACKS2 component propagation, auxiliary XLMD guesses and
distributed thermal charge integration were not executed.
