# Seeded velocity initialization

`velocity_initialization` creates mass-scaled random translational
velocities, optionally removes collective momentum, and sets their
temperature. `initialize_velocities` returns just the initialized State.
Both use the standard library and preserve unselected particles, spin
and all other State fields.

```python
from matterweave import initialize_velocities, velocity_initialization

state = initialize_velocities(state, .2, 71219)
result = velocity_initialization(
    state, .2, 71219, distribution='gaussian', remove_angular=True)
print(result.uniform_draws, result.rescale_factor)
print(result.generated_kinetics.temperature, result.final_kinetics.temperature)
state = result.state
```

The [example](../examples/velocity_initialization.py) creates a four-site
fixture or initializes a native JSON state:

```sh
python3 examples/velocity_initialization.py --distribution gaussian --out velocities.json
python3 examples/velocity_initialization.py --input fluid.json --temperature .1 --seed 81797
```

## Raw draws and thermal normalization

Default distribution=uniform follows source velocity create: each raw
component lies between -0.5 and 0.5. distribution=gaussian uses the polar
Gaussian transform with unit variance. Both are multiplied by 1/sqrt(mass)
before collective momentum is removed. Gaussian draws are Maxwellian raw
velocity samples; the subsequent momentum projection and fixed-energy
normalization impose the same finite-population conditioning as source
velocity create.

Default remove_linear=True subtracts the selected COM velocity. Optional
remove_angular=True additionally removes orbital rotation. The latter
uses [momentum correction](momentum.md) and its relative inertia tolerance,
default eigen_tolerance=1e-12. Particle spin is preserved. Initial angular
removal does not subtract extra temperature degrees of freedom automatically;
the temperature convention is supplied explicitly below, matching source
creation behavior.

The generated field is normalized by
[temperature rescaling](temperature-scaling.md). Default extra_dof is the
dimension, matching source's default compute temp. constraint_dof and
boltzmann follow kinetic_analysis. Temperature is in native energy units
for boltzmann=1. For a constrained partial group, provide its constraint
count explicitly. This operation initializes velocities without projecting
molecular velocity constraints afterward.

Default add=False replaces selected old velocities. With add=True the
normalized generated field is added to the old field, as source sum yes
does. generated_kinetics records the normalized new field before addition;
final_kinetics measures the resulting State and generally has a different
temperature. A prescribed streaming bias is not inferred. Use explicit
velocity fields or bias-preserving temperature rescaling to retain such
motion in a separate operation.

Target zero creates a zero generated field. Positive temperature requires
enough remaining thermal motion and valid temperature degrees of freedom.
For example, default COM removal from a singleton leaves no field to
normalize. An empty selected group returns the original State without
draws. Replaced old velocities need not have representable kinetic energy;
only the new selected field and, when adding, the final field must do so.

## Stream conventions

All modes use the source Park/Miller integer recurrence. Uniform values
multiply its current integer state by the stored double constant 1/modulus.
Gaussian sampling rejects points outside the unit disk, returns the second
polar component first, and retains the first component for the next draw.
Both distributions consume three components per sampled particle even in
two dimensions; generated z velocity is then set to zero.

- loop=all consumes samples for every primary owner in sorted-ID order,
  including unselected particles. Only selected rows are stored. Native
  IDs may be zero, negative, gapped or wide; sorted rank maps to source
  consecutive IDs 1 through N. Adding or removing an owner changes that
  ordering. This extends source loop all, which requires consecutive IDs.
- loop=local is the serial rank-zero source stream: 100 uniform warmup
  draws, then selected storage order. It does not model MPI rank ownership.
- loop=geom derives an independent seed from each selected coordinate,
  warms up five uniform draws and samples its three components. It uses
  the source signed-byte Jenkins hash, native byte order and the actual
  27-bit source mask. Storage permutation leaves an owner's raw samples
  unchanged.

For all and local, seeds are integers from 1 through 2147483646, excluding
the degenerate zero-modulus stream. Geometry hashing also accepts the
positive signed-32-bit endpoint 2147483647 because the hashed state is
nonzero. The same seed is supplied afresh on every initialization; no
global Python random state is modified.

Geometry hashing uses primary coordinates by default: periodic fractional
images are folded into the cell, while already primary coordinates retain
their existing bits. wrapped=False hashes stored unwrapped positions.
Cell-free states use their stored positions. Geometry hashes are sensitive
to coordinate bits and platform byte order, as source loop geom is.
Source read/remap roundoff can therefore change a geometry stream even
when a smooth force calculation would see negligible differences. Exact
source controls use binary-exact coordinates and cell transformations.

dimension=2 generates x/y velocities and discards the sampled z component.
If angular removal is requested, selected positions must share a plane of
constant z. The option controls this initialization and its degrees of
freedom; it does not install a two-dimensional integrator.

## Returned data and bounds

`VelocityInitialization` contains state, selected ids, seed, distribution,
loop, raw_velocities, uniform_draws, removed_center_velocity,
removed_angular_velocity, rescale_factor, generated_kinetics and
final_kinetics. Raw rows precede momentum correction and normalization;
they are zero outside the group. uniform_draws counts actual recurrence
advances, including warmup and Gaussian rejections. Spin and other
metadata are retained in state.

Default max_atoms=1000000 bounds the full primary population because
loop all visits every owner. Default max_draws=10000000 bounds recurrence
advances across the whole call, including all geometry seeds. Invalid
seeds, flags, groups, distributions, limits and nonrepresentable results
raise ValueError without mutating the input State.

## Source and independent validation

Conventions follow the pinned
[velocity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst),
[Velocity::create](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp)
and [Park/Miller implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/random_park.cpp).
The base velocity command owns these serial RNG conventions; it has no
separate suffix implementation. Native angular rank selection follows its
relative tolerance rather than the source's unit-dependent determinant
branch, audited under momentum correction.

One separate small-mass audit uses valid normal masses 3e-308. Source
velocity-square arithmetic overflows before the small mass is applied,
and its final generated field collapses to zero. Native factored kinetic
moments retain the requested finite temperature. Independent native mass
checks extend from 1e-309 through 1e308.

The [benchmark](../benchmarks/velocity_initialization.py) archives source
decks, raw before/after velocity and spin dumps, full native diagnostics
and [results](../benchmarks/results/velocity-initialization/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.velocity_initialization --lmp /path/to/lmp \
  --out benchmarks/results/velocity-initialization
```

Matched controls cover all streams and distributions, seeds near both
ends of the valid range, linear/angular removal, addition, zero/positive
targets, groups, finite particles, tilted/unwrapped cells, two dimensions,
explicit extra degrees and actual source SHAKE counts. Independent checks
use modular jump-ahead through draw 10000, 100-digit polar equations and
mass-weighted raw distribution moments. Twelve native point/sphere/body
ensemble continuations produce identical seeded results after restart.
