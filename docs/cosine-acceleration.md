# Cosine acceleration drive

`CosineAcceleration` applies the external acceleration used in periodic
perturbation viscosity calculations:

    acceleration_x = amplitude*cos(2*pi*z/Lz)
    force_x = mass*acceleration_x
    force_y = force_z = 0

```python
from matterweave import CosineAcceleration, evaluate

model = CosineAcceleration(.01, particles=(0, 2))
forces = evaluate(state, (model,)).forces
```

The x force uses each selected owner's current mass, Cartesian z and
current cell z length. Phase is periodic even if the z periodic flag is
false. Reducing z modulo Lz before multiplication preserves periodic
winding and avoids raw angle overflow. Orthogonal and restricted
triclinic cells use the same Cartesian-z definition. The model describes
a three-dimensional drive, as in source accelerate/cos.

## Dynamics, work and pressure

The force field has nonzero curl. It supplies external mechanical work,
has no scalar potential energy, and its Evaluation reports energy zero.
For a rectangle of x width one from z=0 to z=Lz/2, a mass two with amplitude
.5 gains two units of loop work. A zero energy entry does not make driven
total or thermostat extended energy conserved. Energy minimization rejects
this dynamics-only model, including through a JSON run file.

The model works with native serial and NumPy dynamics, point/sphere/body
particles, existing pair potentials, ensembles, staged protocols and
embedded binary checkpoints. It changes center forces only, with no
intrinsic torque or direct spin damping. Positions and velocities evolve
through the chosen integrator. No thermostat is installed by this force.

Default virial_mode='none' excludes the drive from pressure, matching the
source. Optional virial_mode='position' returns the applied force's moment
about the fixed origin. Its only possibly nonzero entries are xx in the
upper tensor and yx/zx in the lower tensor. This optional moment is an
external force moment, not a derivative of a scalar cell energy. The
choice is serialized and restored. NPT uses the current cell length when
evaluating the acceleration at each step.

## Parameters and finite range

amplitude is a finite signed acceleration, including zero. particles=None
selects all current owners; explicit distinct integer IDs are fixed and
must exist at evaluation. Empty selection is allowed. max_atoms defaults
to 1000000 and bounds candidate selections and constructor iterators.
A current Cell is required. Invalid parameters, missing selected IDs,
exceeded bounds or unrepresentable requested forces/moments raise
ValueError.

Mass, amplitude and evaluated cosine are combined dimensionally. Zero
amplitude leaves all forces zero without evaluating phase. Source computes
the raw angle first, which can overflow even for a finite periodic phase;
its zero drive can then multiply NaN by zero. Separate audits retain both
cases, while native force values remain finite.

`total_force(state)` returns the sum of applied forces. A selected group
need not have zero net force for a finite sample of phases. Shape, charge,
orientation and angular momentum do not change the acceleration law.

## JSON and example

The style name is cosine_acceleration in either run-file potential form:

```json
{"style": "cosine_acceleration", "amplitude": 0.01,
 "particles": [0, 2], "virial_mode": "none"}
```

The [example run](../examples/cosine_acceleration.json) combines shifted
LJ interactions and a small drive. The
[Python example](../examples/cosine_acceleration.py) reports final kinetic
energy and [cosine-flow analysis](cosine-flow.md):

```sh
PYTHONPATH=. python3 examples/cosine_acceleration.py
PYTHONPATH=. python3 -m matterweave --input examples/cosine_acceleration.json \
  --backend numpy --pressure --checkpoint cosine-drive.npz
```

A viscosity estimate also requires density, an averaged steady velocity
amplitude, consistent units and an appropriate weak-drive extrapolation.
A short example trajectory does not establish those conditions.

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [accelerate/cos manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_accelerate_cos.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MISC/fix_accelerate_cos.cpp)
- [companion kinetic analysis](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MISC/compute_viscosity_cos.cpp)

Source applies acceleration along x, varies it with Cartesian z, uses
per-owner masses, adds no potential energy/virial and is not invoked in
minimization. Native rejects energy minimization rather than silently
removing the drive there. Its optional position moment and bounded
selections are explicit extensions. The source rejects two-dimensional
runs; native State dynamics use three-dimensional coordinates.

The [archive](../benchmarks/results/cosine-acceleration/README.md) retains
matched source forces, shifted-LJ/drive energies, default virials, positions
and velocities, two separate phase audits, independent 100-digit forces,
closed acceleration/work results and twelve exact driven ensemble
continuations. The local reference includes MISC. Finite-body rotation
is not claimed by the source center-trajectory comparisons; native shape/
spin continuation is checked independently.
