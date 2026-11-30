# Fast-forward Langevin integration

FastForwardLangevinIntegrator advances fixed-cell point particles with the
source FFL sequence: an Ornstein-Uhlenbeck (OU) half bath, velocity Verlet,
and a second OU half bath. It includes inertial motion and both physical
force kicks:

```python
from matterweave import FastForwardLangevinIntegrator

integrator = FastForwardLangevinIntegrator(
    temperature=.1, damping_time=.03, seed=271828, flip='rescale')
```

Pass it as integrator to array_md.periodic_md. A run file with integrator
style ffl selects NumPy automatically. No separate NVE integrator or second
thermostat is needed. particles selects zero-based owner rows for both the
bath and Hamiltonian motion; unselected rows retain their stored positions
and velocities. A missing selected row fails even in a zero-step run.

## Half baths and flips

For temperature T, damping time tau, current dt and particle mass m, each
half bath first forms

    c = exp(-dt/(2*tau))
    candidate = c*v + sqrt((1-c*c)*T/m)*Normal(0,1)

The three Gaussian components are independent. Temperatures are native
thermal energies with k_B=1. Damping time and integer seed must be positive;
T is nonnegative. Particle mass enters both the OU variance and physical
force kicks. No particle temperature degree correction or COM removal is
inserted into this bath.

The flip option applies to each particle separately:

- no_flip retains the candidate unchanged.
- hard reverses each candidate component whose sign opposes its old component.
- soft reflects a candidate with negative old/new dot product through the plane
  perpendicular to the old velocity.
- rescale retains the old velocity direction with the candidate speed.

rescale is the default. These operations preserve the candidate's speed in
exact arithmetic while changing directional persistence. An old zero vector
has no direction to retain: native rescale uses the freshly sampled candidate.
At zero T it remains zero. The consulted source instead divides by its zero
old norm and produces invalid motion; both cold/warm source failures are
archived separately. A zero old component does not impose a sign for hard.

After the initial half bath, selected velocities receive dt*F/(2*m), then
positions receive dt*v. Native post-drift coordinate operations run before
new force evaluation. Selected velocities receive the second force half
kick and the final half bath. Scheduled end-of-step operations retain their
normal placement after that completed integration step. The saved force is
the actual integration-phase evaluation, which can precede the final bath
velocity for a velocity-dependent force model.

## Temperature clocks and random phase

A fixed temperature, linear final_temperature/ramp_steps ramp, or native step
expression with parameters is supported. start_step defines the target's
clock origin. Both half baths of destination step n use the target at n-1,
matching the source update for the following step. step_offset translates
a local engine clock when needed. Native protocols rebase it automatically
so target formulas keep their absolute completed-step clock across stages.
The actual current-stage dt sets each OU coefficient.

Native uses Python Random; source uses Marsaglia. All three Gaussian
components are drawn for each selected row in order in each half sweep,
including at T=0. The phase retains the complete random state and Gaussian
cache. A same-algorithm, same-seed stage carries this phase and cumulative
heat while parameters change. A changed seed explicitly resets the random
stream, step count and heat ledger. Leaving this algorithm and later starting
it again creates a new segment. Empty selections skip unused target/noise
calculations and leave the random state unchanged.

The reserved name matterweave.ffl-v1 identifies complete portable parameters,
random state, completed-step count, heat and half-step flag. Only completed
half=0 states can be checkpointed or reconstructed as restart states; an
internal midpoint has half=1. Restart rebuilds the native callbacks without
the input file. It also preserves the cached velocity-dependent force phase,
charge fields and embedded protocol. Generic user CustomIntegrator callbacks
still require their original functions. Existing Brownian algorithm names,
random phases and numerical updates retain their earlier conventions.

## Heat, numerical range and scope

fast_forward_heat(frame) returns cumulative nuclear kinetic energy removed
by the OU sweeps in native energy units. Heating gives a negative value.
It uses actual stored pre/post-bath velocities, including their final rounded
flip. Physical force kicks, charge baths and explicit end operations are not
included in that tally. For free particles K+heat is constant to rounding;
with conservative forces, Hamiltonian splitting retains ordinary Verlet
integration error. This helper does not assert a conserved total when other
external work is present. No extended-energy column is exposed for this
integrator; use the heat helper with the desired mechanical diagnostics.

The noise complement is formed without losing a small dt/tau to exponential
subtraction. Dimensional products combine before rounding. Flip signs,
reflection contractions, kick/coordinate products and heat differences use
exact component products. Scaled norms retain valid rescaling when ordinary
velocity squares overflow, and rescaling does not require its intermediate
speed ratio to fit. Required noise coefficients, output coordinates/velocities
and cumulative heat must be representable. max_atoms defaults to one million.

This path accepts fixed-cell point geometry and native forces. Radius/omega
spheres, quaternion bodies, NVT/NPT, another Langevin thermostat and RATTLE
are rejected. It implements the single-step source Verlet arrangement;
rRESPA and distributed source execution are not represented. Generic force
callbacks retain their normal callback/restart requirements. It does not
infer a force field, alter constraint degrees or assign inertial spin.

## Input and example

```json
{"integrator": {"style": "ffl", "temperature": 0.1,
                "damping_time": 0.03, "seed": 271828,
                "flip": "rescale"}}
```

See the [input](../examples/fast_forward_langevin.json) and
[trajectory/heat runner](../examples/fast_forward_langevin.py). Point particles
initially at rest are supported, including the default rescale mode. Use a
native checkpoint to retain noise and heat; an ordinary coordinate trajectory
does not encode this integration phase. Selected rows refer to native row
order, including when loading an external coordinate format.

## References and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_ffl.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_ffl.cpp) and
[interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_ffl.h). The half-bath/Verlet order, four
flip meanings, group integration and lagged target clock follow source.
Native extends its restart behavior with complete random/heat state; source
does not save its RNG for exact restart. Native zero-direction rescaling,
step expressions and range handling are explicit conventions above.

[Reproducible evidence](../benchmarks/results/fast-forward-langevin/README.md)
contains 256 matched source trajectories and 2304 frames over free, Morse,
spring and velocity-drag systems. Forty independent checks cover 100-digit
OU/kick/flip recurrences and closed free cooling/heat. Eight statistical
controls compare source/native free radial energy laws and directional
behavior with declared six-standard-error and DKW bounds. Shared source
random numbers isolate the lagged temperature ramp across a changed timestep
without fitting a random path. Zero-direction and small-time source audits,
large-range native controls, dynamic charges, coordinate/end operations and
deleted-input carried/reseeded protocols are separate. All 296 complete
physical/random/heat checkpoint continuations are exact.
