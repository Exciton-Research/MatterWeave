# Point Brownian dynamics

BrownianIntegrator advances fixed-cell point particles in the overdamped
limit, using the current force instead of an inertial velocity kick:

```python
from matterweave import BrownianIntegrator
from matterweave.array_md import periodic_md

integrator = BrownianIntegrator(temperature=.05, friction=.7, seed=271828,
                                distribution='gaussian')
frames = periodic_md(positions, velocities, cell, potentials=models,
                     integrator=integrator, dt=.001, steps=100)
```

This NumPy integration mode is separate from the inertial Langevin bath.
It requires a positive scalar friction gamma and nonnegative temperature T,
with the package's thermal-energy convention k_B=1. All native point-force
families remain available. A fixed Cell is required; orthogonal/skew and
partially periodic/open directions retain their usual native geometry.
Radius/spin spheres, ellipsoid bodies, NVT/NPT, an additional Langevin bath
and RATTLE constraints are rejected. Rotational Brownian variants are not
implemented by this point integrator.

## Update and reported velocities

Each selected owner's increment is

    delta_x = dt*F/gamma + sqrt(2*T*dt/gamma)*Z

for distribution='gaussian', where Z has three independent standard-normal
components. distribution='uniform' is the source-compatible default:
replace the noise term by sqrt(24*T*dt/gamma)*(U-.5), with U uniform on
[0,1). Both have covariance 2*T*dt/gamma per coordinate. distribution='none'
disables noise. Native T=0 also has zero noise, while still consuming the
specified uniform/Gaussian draws; a later stage can warm the same sequence.
Source requires T>0 even with rng none; native zero temperature is an
explicit extension.

Forces are evaluated at the initial state. Each step drifts from the
previous force, applies existing post-drift coordinate operations, then
evaluates fresh forces. There is no inertial final half kick. A velocity-
dependent force sees the current Brownian drift velocity, as in the
source. Native charge dynamics can retain its existing charge half kicks
around this point-coordinate step. General user callback integrators
retain their existing charge restriction.

Mass does not enter the Brownian position update. The reported velocity
is the intended increment divided by dt, computed before coordinate
rounding. It is a displacement/drift diagnostic, not an inertial thermal
velocity. The initial frame retains supplied velocities. Kinetic energy,
kinetic temperature and kinetic pressure computed from these velocities
do not estimate the input bath temperature or a canonical momentum
ensemble. Potential energy and forces retain their ordinary definitions.
No conserved extended energy is reported for this dissipative integrator,
including when charge motion is present.

Dimensional force/friction and time products are combined before rounding.
The thermal velocity coefficient uses a scaled square root of its exact
ratio. Selected active directions require a finite noise-velocity amplitude,
reported velocity and final coordinate. A finite drift velocity can survive
when its coordinate increment falls below floating range. Inactive groups
or fully frozen axes do not require an unused noise coefficient to fit.

## Owners, axes and integration control

particles selects zero-based native owner rows; None follows all owners.
Missing rows are rejected even in a zero-step run. Unselected owners keep
both their coordinates and supplied velocities; there is no implicit NVE
update for the rest of the system. axes is a triplet of booleans, default
all true. A false component freezes that selected coordinate and reports
zero velocity there. It does not redefine the simulation dimension or
its pressure/temperature convention. An empty selection is a valid no-op.
max_atoms defaults to one million and bounds owners and selected rows.

This object provides exclusive time integration. It cannot be combined
with NVE-style velocity kicks, a thermostat setting or a pressure ensemble.
Existing force models, reflections, recentering and other compatible native
coordinate operations keep their established phases. Additional velocity
operations change the reported drift velocity; they do not replace the
Brownian input temperature or its mobility/noise law.

## Run files, stages and exact continuation

```json
{"integrator": {"style": "brownian", "temperature": 0.05,
                "friction": 0.7, "seed": 271828,
                "distribution": "gaussian"}}
```

This top-level setting selects the NumPy backend automatically. Explicit
--backend python is rejected. All other ordinary input fields, imported
coordinates and native potential specifications keep their existing
meaning. An initial conservative minimization may precede the dynamics;
Brownian motion is not used inside minimization.

The [input](../examples/brownian.json) and [runner](../examples/brownian.py)
write an extended XYZ trajectory. The CLI also accepts --checkpoint and
--resume without a Python callback argument.

The built-in stores its complete parameters, random generator state,
cached Gaussian and completed-step count in the existing portable
integration-state schema. Saving/restoring never uses executable pickle.
Automatic restart reconstructs only the registered Brownian algorithm;
unregistered CustomIntegrator names still require the user's callbacks.
Explicit Brownian overrides must match the saved parameters. The internal
algorithm name matterweave.brownian-v1 is reserved for this built-in.
Historical checkpoint formats keep their existing handling.

A protocol stage can replace integrator settings or use integrator:null
to return to ordinary integration. With the same Brownian seed, later
stages retain the complete random sequence even when dt, temperature,
friction, distribution, selected rows or axes change. A changed seed
explicitly starts a new sequence. Stage boundaries still emit duplicate
physical steps. On leaving Brownian motion, the next integrator inherits
the last reported velocities; no new momentum distribution is invented.
Checkpoint continuation also works after deleting the original JSON.

Random numbers use Python's portable Random state. Source uses its own
Marsaglia generator, so stochastic trajectories are not asserted to match
sample by sample. Exact native continuations are checked with the tested
runtime and settings; independent checks verify the noise law and drift.

## Source and independent validation

At source revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_brownian.rst),
[point integrator](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian.cpp),
[coefficient and RNG initialization](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/BROWNIAN/fix_brownian_base.cpp)
and [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_brownian_kokkos.cpp).
The KOKKOS variant was inspected but not executed. Its displacement/velocity
convention matches the base path, with its own device random generator.
Source does not store this fix's random state in restart files; native
explicitly embeds it. Source divides its rounded increment by dt, while
native preserves the pre-rounding drift ratio. Matched ordinary-range
deterministic controls quantify that arithmetic difference.

[Results and raw files](../benchmarks/results/brownian/README.md) record
144 deterministic source controls and 1296 frames, spanning Morse,
spring/uniform and velocity-active forces, groups, masses, friction,
timesteps and orthogonal/skew cells. Forty-eight independent controls
check 100-digit harmonic Euler solutions and literal seeded uniform/
Gaussian noise sequences. Eight free-diffusion controls each use 2048
owners over 32 steps, checking source and native mean, mean-square
displacement and cross covariance against D=T/gamma. They use different
source/native generators and retain their raw results.

Additional native runs check selected/frozen directions, dynamic charge
and deleted-input protocols that either carry or reseed the random phase.
Four range controls cover tiny friction, tiny displacement with finite
drift velocity and inactive noise. All 164 native random/physical
checkpoint continuations are exact.
