# A separate finite-temperature charge bath

ChargeDynamics accepts bath_temperature and bath_seed together with
its damping_time. These control fictitious charge velocities independently
of nuclear translation, spin and their ensemble:

```python
from matterweave import ChargeDynamics

motion = ChargeDynamics(charge_model, mass=.05, damping_time=.3,
                        bath_temperature=.02, bath_seed=83)
print(motion.temperature(state), motion.expected_bath_power(state))
```

The temperature uses reduced energy units with Boltzmann factor one. The
seed must be a positive integer. Positive temperature requires both a
seed and a positive damping time. Temperature zero retains the existing
[cold charge bath](charge-damping.md), including its arithmetic and lack
of random kicks. Omitting damping retains the Hamiltonian charge model.
Nuclear thermostat settings neither set nor reset these charge parameters.

## Constraint and fluctuation-dissipation law

A charge half-kick first applies the existing exponential fixed-gradient
response. It then adds Gaussian noise with unconstrained per-site variance
T*(1-exp(-2*h/tau))/M_i. The noise is projected in the fictitious-mass metric
so that its selected sum is zero:

```text
eta_i = sqrt(T*(1-exp(-2*h/tau))/M_i) * normal_i
eta_i' = eta_i - (1/M_i)/sum(1/M_j) * sum(eta_j)
```

This gives covariance T*(1-exp(-2*h/tau)) times
(diag(1/M)-outer(1/M,1/M)/sum(1/M)). For a constrained two-site system,
either charge rate has variance T*(1-exp(-2*h/tau))/(M1+M2). There are
N_selected-1 free charge modes. A singleton has no thermal noise. Other
charge sites retain zero rates and their fixed charges. A nonzero selected
total charge changes the equilibrium position, and does not add a free mode.

Exponential coefficients use expm1. Variance scaling uses exact dimensional
ratios and binary rescaling before its square root, retaining subnormal
responses when bare h/tau rounds to zero. Noise projection uses rational
products and sums before rounding. This retains constrained noise when
large unequal-mass individual draws would otherwise cancel to zero.
The remaining stochastic/force split has finite-timestep sampling error;
resolve the charge frequencies and verify the chosen dt for the model.

## Random identity and continuation

Each Gaussian draw has a separate Python Random stream keyed by the bath
seed, absolute integer step, half-kick phase and persistent particle ID.
Initial and final half-kicks use different phases, including at a stage or
checkpoint boundary. Selected storage permutations preserve per-ID draws.
No mutable random-generator state is needed in a checkpoint. Direct callers
of kick use phase=0 for the first half and phase=1 for the last; ordinary
integrators supply these phases. Thermal kick durations must be nonnegative,
and a thermal run requires a nonnegative integer starting step.

Existing checkpoints embed the parent model, bath parameters, charges and
charge velocities. Fixed-cell NVE/NVT/Langevin and all existing NPT modes
support point, sphere and body particles with an independent charge bath.
Protocols retain this behavior after their source JSON is deleted.
Reproducibility uses the recorded Python random implementation and ordinary
floating math; no cross-version or source-RNG equivalence is asserted.

## Diagnostics and energy

motion.temperature(state, boltzmann=1) reports the selected constrained
charge temperature. The physical nuclear temperature and pressure exclude
fictitious charge kinetic energy. Frames retain charge_kinetic_energy and
report extended_energy=None when this bath exchanges energy.

motion.damping_power(state) still measures positive frictional removal,
sum(M_i*v_i*v_i)/tau. It does not include the random heat input.
motion.expected_bath_power(state) reports the mean instantaneous net
removed power:

```text
(sum(M_i*v_i*v_i) - (N_selected-1)*bath_temperature) / tau
```

This can be negative for a cold charge phase. It is the continuous generator
expectation, rather than realized heat over a finite stochastic kick.
No accumulated bath heat is stored. Diagnostic dimensional products are
formed before their final floating result; a requested unrepresentable
result raises ValueError.

The [input](../examples/charge_bath.json) and
[Python example](../examples/charge_bath.py) use a charge bath at .02 and a
separate nuclear NVT target .1:

```sh
PYTHONPATH=. python3 examples/charge_bath.py
PYTHONPATH=. python3 -m matterweave --input examples/charge_bath.json \
  --backend numpy --pressure --checkpoint thermal-charge.npz
```

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [Langevin manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_langevin.rst) and
  [force implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_langevin.cpp), friction and noise scaling
- [QEq manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qeq.rst) and
  [dynamic inner solver](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/QEQ/fix_qeq_dynamic.cpp)
- Native [charge energies and constrained masses](charge-dynamics.md)

LAMMPS Langevin acts through velocity-Verlet forces and uniform random
variates; native charge kicks use an exponential response and projected
Gaussian variates. The source benchmark maps independent charge dimers to
one-dimensional spring oscillators with mass M1+M2. It compares ensemble
moments with the same analytic finite-time covariance. Source qeq/dynamic
remains an inner charge minimization, and is not this thermal propagator.
Individual source and native stochastic trajectories are not compared for
equality, and their sampled endpoint moments have finite sampling error.

The [archive](../benchmarks/results/charge-bath/README.md) retains source
ensembles, native samples, analytic covariance checks, independent scalar
stochastic paths and exact shape/ensemble/protocol continuations. Unit
checks independently measure constrained unequal-mass Gaussian covariance,
exercise extreme mass/variance scales, fixed/singleton limits, absolute-step
phase streams and unchanged zero-temperature behavior. ACKS2 component
propagation and auxiliary XLMD guesses remain separate extensions.
