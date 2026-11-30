# Chunk centers, shape and mechanical moments

`chunk_mechanics` measures mass centers, center velocities, shape, inertia,
angular momentum and collective rotation for arbitrary chunk assignments.
Optional supplied forces or an Evaluation add net force, torque and lab
power. It observes an immutable snapshot and consumes supplied force data;
it does not evaluate a model.

```python
from matterweave import chunk_mechanics, evaluate

result = chunk_mechanics(state, (1, 1, 2, 2), evaluate(state, potentials))
for chunk in result.chunks:
    print(chunk.center, chunk.inertia, chunk.angular_velocity, chunk.torque)
```

Assignment, explicit chunk ordering, label zero, gaps, group filtering and
empty chunks follow [chunk kinetic analysis](chunk-kinetics.md). Each record
retains label, selected IDs, count, mass, center, center_velocity, inertia,
angular_momentum, a complete [gyration record](gyration.md), a complete
[collective rotation record](group-rotation.md) and optional
[force moments](force-moments.md). Aggregate IDs follow input owner order.
Empty chunks have zero moments and rank zero. With no forces, force and
torque are None; supplied zero forces instead give measured zeros.

Coordinates are unwrapped. Local position differences and centered
velocities preserve translation/boost invariance before forming moments.
wrap_center=True wraps only the displayed center into the current cell's
periodic directions. Gyration centers, force-moment origins, lever arms and
all mechanical moments retain their unwrapped definitions. The default
center is unwrapped; wrapping requires a cell.

## Separate intrinsic conventions

Three flags are deliberately independent:

* intrinsic=True includes each finite particle's shape inertia and spin in
  the reported inertia and angular_momentum. This matches current source
  inertia/chunk and angmom/chunk. intrinsic=False retains point-center work.
* rotation_intrinsic=False fits angular velocity from orbital inertia and
  orbital momentum, matching the actual source omega/chunk implementation.
  True includes shape/spin in that fit. Its rotation record retains the
  actual inertia and momentum used, rank, energy and discarded momentum.
* torque_intrinsic=False reports orbital force torque around the unwrapped
  mass center, matching source torque/chunk. True adds supplied owner
  torque and its world-spin power. Force power always uses laboratory
  velocities, even though the rotation fit uses centered velocities.

Source's finite inertia/angular-momentum diagnostics were extended in
September 2026; its omega/chunk still separately computes orbital-only
moments. Thus the source angular velocity is not generally the inverse of
its separately reported finite inertia times its finite angular momentum.
The native flags expose this distinction. A single spinning finite sphere
has zero default orbital omega and nonzero spin momentum; enabling intrinsic
rotation recovers its spin omega.

Inertia order is **xx,yy,zz,xy,yz,xz**. Gyration order is
**xx,yy,zz,xy,xz,yz**. Neither tensor is silently reordered. Gyration uses
owner centers, not finite-shape inertia. Its tensor has squared distance
units, while its radius has distance units. Net forces and torque inputs use
primary owner order. A completed Evaluation may supply both arrays; explicit
torques cannot also override Evaluation torques. No potential or history
provider is invoked by this analysis.

Default eigen_tolerance=1e-12 uses relative principal inertia clipping,
including singular line chunks. Defaults max_atoms=1000000 and
max_chunks=1000000 bound candidate owners and chunks. All required local
coordinates, mass totals and reported moments must be representable;
invalid inputs/results raise ValueError. Native covers its point, sphere,
ellipsoid and mixed State representations; it does not add line, triangle,
body-package or superellipsoid state formats.

## Source and independent validation

Pinned manuals and implementations were consulted for
[COM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_com_chunk.rst),
[VCM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_vcm_chunk.rst),
[inertia](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_inertia_chunk.rst),
[angular momentum](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_angmom_chunk.rst),
[omega](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_omega_chunk.cpp),
[gyration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_gyration_chunk.cpp)
and [torque](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_torque_chunk.cpp).
Other implementations have corresponding compute_*_chunk.cpp names in
the same source directory. There are no separate accelerator variants of
these chunk computes.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_mechanics --lmp /path/to/lmp \
  --out benchmarks/results/chunk-mechanics
python3 examples/chunk_mechanics.py --wrap-center
```

The [benchmark](../benchmarks/chunk_mechanics.py) retains raw inputs,
screens and [results](../benchmarks/results/chunk-mechanics/results.json).
Controls simultaneously compare count, mass, center, VCM, finite inertia,
finite angular momentum, orbital omega, gyration radius/tensor, net force
and orbital torque. Cases include finite/mixed owners, groups, label zero,
gaps, empty chunks, tilted/unwrapped cells, wrapped centers and two
dimensions. A dipolar sphere case verifies nonzero source owner torques
while source chunk torque remains orbital. Explicit diameter and mass
settings preserve the matched finite-particle geometry in this hybrid case.

Independent checks use 100-digit point moments, the inertia/gyration trace
identity and closed rotating line chunks with prescribed force couples.
Nearly collinear source audits retain its dimensional determinant branch
and predict the changed angular mode at different length units. Native
relative rank remains consistent. Native ensemble continuations compare
all records, including both rotation/spin choices and supplied evaluated
forces, exactly after restart.
