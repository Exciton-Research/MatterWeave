# CSLD normalized Gaussian velocity mixing

CSLDTemperature applies the source temp/csld velocity-mixing convention to
selected center thermal velocities at the end of each completed timestep:

```python
from matterweave import CSLDTemperature

bath = CSLDTemperature(temperature=.2, damping_time=.03,
                       seed=271828, remove_com=True)
```

Include it in potentials for velocity_verlet or array_md.periodic_md. It
can heat an initially stationary group. It supplies no force, torque,
potential energy or virial and does not integrate positions. Existing
inertial dynamics supplies the coordinate step. Finite-particle spin and
other physical State fields are retained.

## Finite-step mixing law

Let u be the selected thermal velocity, with streaming bias removed, and
let nu be its temperature degrees of freedom. Independent normal variates
form a mass-metric noise velocity g_i = Normal(0,1)/sqrt(m_i). The same
selection, component and COM projection is applied to this noise. If its
thermal kinetic energy is K_g, then

    c = exp(-dt/tau)
    b = sqrt((1-c*c)*nu*k_B*T/(2*K_g))
    u_new = c*u + b*g_thermal

The old streaming bias is restored afterward. No per-particle random velocity
is retained as hidden state. The normalized random contribution has energy
Q=(1-c*c)*nu*k_B*T/2 at each action. At zero initial thermal energy the final
energy is exactly Q up to floating-point rounding. At T=0, thermal kinetic
energy decays by exp(-2*dt/tau), retaining the old bias.

This follows the source CSLD noise normalization rather than an unnormalized
Ornstein-Uhlenbeck update. Its finite-step fluctuations are also distinct
from [CSVR](canonical-rescale.md). For initial thermal energy K and actual
projected noise-space dimension d, the conditional moments are

    E[K_new | K] = c*c*K + Q
    Var[K_new | K] = 4*c*c*K*Q/d

The random cross term is a projection of a uniform unit direction in that
mass-metric subspace. Its fourth central moment is
3*Var(K_new|K)^2*d/(d+2). These finite-step moments, not exact gamma-energy
stationarity at arbitrary dt, are the tested stochastic law. In a free group
with fixed selection, the stationary mean is nu*k_B*T/2 and variance is
4*c*c*(nu*k_B*T/2)^2/(d*(1+c*c)); timestep and degree conventions matter.

## Biases, selection and temperature

Parameters share [temperature rescaling](temperature-rescale.md) conventions:
particles selects native owner IDs; region can move with the absolute step;
axes selects center components; remove_com retains the old selected
mass-weighted center velocity. extra_dof defaults to three and boltzmann to
one. Temperatures are nonnegative; damping_time, boltzmann and integer seed
are positive. A scalar target, ramp or step expression with parameters is
supported. Groups with fewer than one corrected degree are skipped without
evaluating the target. Zero thermal energy is allowed.

For active component count a and N selected owners, the actual noise dimension
is d=a*N without COM removal and d=a*(N-1) with COM removal. Corrected nu may
differ from d because of extra_dof. This difference is retained when normalizing
the random temperature. No canonical distribution for unthermostatted spin,
inactive components or a multiply thermostatted system is implied.

Native projects the noise into the same thermal subspace as the old velocity.
This preserves inactive components exactly and restores the old COM bias to
floating-point precision. The consulted source CSLD implementation instead
computes its bias from newly generated velocities before removing bias from
held old velocities, and mixes unprojected inactive noise. With temp/com it
changes COM even at zero bath temperature; with temp/partial it perturbs
inactive components at positive temperature. These are actual isolated source
audits in the benchmark. Native intentionally retains its documented bias
invariants rather than reproducing those source behaviors.

## Random phase, range and diagnostics

A private Python Random stream uses the seed and absolute completed step,
with a separate CSLD stream name. It draws all three Gaussian components for
each selected owner in state row order, including inactive components before
projection. Source uses a sequential Marsaglia stream, so stochastic source
paths are compared through conditional laws, not pointwise random draws.
Ordinary checkpoints and embedded model parameters determine the next native
draw without an original input or hidden random-state ledger.

The current stage's dt controls mixing; target, region and random step use
the absolute completed-step clock. Step-keyed draws make repeated evaluation
of the same snapshot reproducible. A changed seed or step changes the draw.
COM/component changes use the same underlying selected-row stream before
projection. Protocol changes and timestep changes remain explicit.

Exact dimensional ratios retain 1-c*c when dt/tau would underflow or a direct
exponential subtraction would vanish. The old-velocity coefficient is retained
directly, including when its square underflows. Scaled square roots and exact
component products avoid unnecessary intermediate range loss. Required
coefficients, output velocities and kinetic diagnostics must remain finite;
unresolvable zero thermal noise is rejected before changing the input state.

response(state,dt) returns the new state, application flag, target, old and
random velocity factors, before/after kinetic analyses, actual per-action
thermal energy removed, and unscaled noise energy. apply(state,dt=dt) returns
only the state. Native exposes no cumulative heat ledger or conserved extended
energy. Source does retain cumulative thermostat heat; matched cooling tests
compare it to independently summed native per-action heat.

## Inputs and continuation

```json
{"style": "csld_temperature", "temperature": 0.2,
 "damping_time": 0.03, "seed": 271828, "remove_com": true}
```

See the [stationary-field input](../examples/csld.json) and
[runner](../examples/csld.py). Native forces keep their ordinary phases;
CSLD changes only the selected completed-step thermal velocities. Cached
velocity-dependent force evaluation, finite geometry, contact history,
cell, charge and bath fields remain independently checkpointed. Exact
continuation does not recompute a force at a different velocity phase.
RATTLE and minimization reject this driven operation. Explicit combinations
with other baths are supported for continuation, with their normal physical
interpretation as combined operations.

## References and validation

References at source revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026) are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_temp_csvr.rst) and
[CSLD implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_temp_csld.cpp). The normalized
Gaussian mix, old coefficient and end-of-step placement follow source;
native bias projection, absolute-step randomness, per-action heat and
range handling are the explicit conventions above.

[Reproducible evidence](../benchmarks/results/csld/README.md) includes 144
matched source cooling controls and heat totals, 48 independent 100-digit
velocity/energy recurrences, 12 conditional distribution/subspace controls,
three actual source bias audits, finite-shape and ensemble continuations,
and 500-digit small-time/large-carry checks. All statistical means and variances
use predeclared six-standard-error bounds and analytic fourth moments.

[Flow-aware stochastic control](flow-stochastic-temperature.md) extends
flow_temperature_control to embedded CanonicalVelocityRescale and
CSLDTemperature models, including projected thermal noise and random restart.
