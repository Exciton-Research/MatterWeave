# Canonical stochastic velocity rescaling

CanonicalVelocityRescale applies the CSVR kinetic-energy transition to
selected translational thermal velocities after each completed timestep:

```python
from matterweave import CanonicalVelocityRescale

bath = CanonicalVelocityRescale(
    temperature=.2, damping_time=.03, seed=271828,
    remove_com=True)
```

Include it in potentials for velocity_verlet or array_md.periodic_md. It
changes velocities after the ordinary force evaluation and integration;
it supplies no mechanical force, potential energy or virial. It does not
integrate positions itself. The default selection is all owners and all
three translation components. Sphere spin and body angular momentum are
retained. Dynamics minimizers and RATTLE reject this driven operation.

## Canonical kinetic transition

Let K>0 be the selected thermal kinetic energy, nu its degrees of freedom,
and T the requested temperature. With k_B=boltzmann and damping time tau,

    c = exp(-dt/tau)
    a = (1-c)*k_B*T/2
    K_new = (sqrt(c*K) + sqrt(a)*R)^2 + a*S
    factor = sqrt(K_new/K)

R is a standard normal variate. S is an independent chi-square variate with
nu-1 degrees of freedom; it is zero for nu=1. The factor is nonnegative,
matching source temp/csvr. Thermal velocity directions are rescaled together;
this operation does not independently randomize particle directions.
It samples the canonical kinetic-energy distribution under this transition,
unlike deterministic weak temperature coupling.

The exact conditional moments are

    E[K_new | K] = c*K + (1-c)*nu*k_B*T/2
    Var[K_new | K] = 2*c*(1-c)*K*k_B*T
                      + (1-c)^2*nu*(k_B*T)^2/2

At equilibrium K has a gamma distribution with shape nu/2 and scale k_B*T.
For T=0, K decays by exp(-dt/tau) each step. A large dt/tau remains a valid
full kinetic resampling limit. Temperature must be nonnegative and damping
time, Boltzmann constant and integer seed must be positive and finite.

Degrees, bias and selection follow [kinetic_analysis](temperature-scaling.md).
particles selects owner IDs, axes selects translation components, and
remove_com retains the selected mass-weighted center velocity. region may
move with the absolute completed step. extra_dof defaults to three, following
source compute temp; fractional corrected degrees nu>=1 are supported with
a continuous gamma variate natively. Source converts nu-1 to an integer in
its noise-sum routine, so fractional-degree behavior is an explicit difference.
Groups with nu<1 are skipped without evaluating a target expression. Nonzero
thermal energy is required; a zero velocity field cannot be heated by scaling.

## Time, randomness and numerical range

temperature can be a scalar, a step expression with parameters, or a linear
ramp using final_temperature and ramp_steps. start_step defines the target
clock origin. The target, moving region and random step use the absolute
completed step, including protocol offsets. The actual current-stage dt
sets the coupling; changing a protocol timestep changes its physical rate.

Native random draws come from a private Python Random stream keyed by the
seed and absolute completed step. It draws one Gaussian and a gamma variate
for nu>1. Repeating an action on the same snapshot gives the same result.
Different seeds or steps give different draws. This convention permits exact
restart without a sequential random-state ledger; source uses a sequential
Marsaglia stream. Stochastic trajectories are compared through conditional
and equilibrium laws, rather than pointwise random-path equality.

The damping coefficients use expm1 or exact small-ratio products to retain
1-exp(-dt/tau) when direct subtraction would give zero. Temperature, damping,
time and energy products combine before rounding. Scaled square roots avoid
intermediate ratio overflow. The resulting factor, velocities, kinetic
analysis and energy diagnostics must be representable; failed actions leave
the input State intact. Streaming biases can still limit resolvable thermal
motion in ordinary floating-point velocity storage.

response(state,dt) returns the new state, application flag, target, factor,
before/after kinetic analysis, actual thermal energy removed at this action,
and Gaussian/chi-square draws. apply(state,dt=dt) returns only the state.
No cumulative heat ledger is stored and no conserved extended energy is
reported. Source temp/csvr does keep a cumulative heat scalar for econserve;
that output is not exposed by this native controller. Per-action heat is
independently summed in the benchmark and compared to source cooling heat.

## Run files and continuation

```json
{"style": "canonical_velocity_rescale", "temperature": 0.2,
 "damping_time": 0.03, "seed": 271828, "remove_com": true}
```

Use this object in potentials; see the [input](../examples/canonical_rescale.json)
and [trajectory runner](../examples/canonical_rescale.py). All parameters and
regions use ordinary native model serialization. Checkpoints retain cached
forces, point/finite-body fields, cell/thermostat/charge state and the absolute
clock needed for the next random draw. No original input file is needed.
The end-of-step phase and velocity-dependent force cache are preserved exactly.

Explicit combinations with other baths remain representable and are covered
by continuation checks; such combinations do not define a single CSVR
canonical ensemble. This controller changes only its selected center thermal
velocities. Potential energy and force-based pressure retain their existing
meanings; reported kinetic pressure uses the stored post-action velocities.

## References and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_csvr.rst) and
[CSVR implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_temp_csvr.cpp). Native uses
its nonnegative factor and end-of-step placement. Absolute-step random draws,
continuous fractional-degree chi-square sampling, exact small-time products,
and per-action heat diagnostics are the explicit native conventions above.

[Reproducible evidence](../benchmarks/results/canonical-rescale/README.md)
includes matched deterministic zero-target source paths and heat totals,
100-digit independent stochastic energy/velocity recurrences, source/native
conditional mean and variance, native gamma-equilibrium stationarity and
predeclared six-standard-error statistical bounds. Two actual source audits
isolate cancellation of 1-exp(-dt/tau); native transitions are checked against
500-digit dimensional calculations. Finite shapes, all existing ensembles,
charges, contact history and deleted-input protocol restart are checked
separately, with complete physical continuation equality.

[Flow-aware stochastic control](flow-stochastic-temperature.md) extends
flow_temperature_control to embedded CanonicalVelocityRescale and
CSLDTemperature models, including projected thermal noise and random restart.
