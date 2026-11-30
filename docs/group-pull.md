# Constant-force group pulling

`GroupPull` applies a total force to an unwrapped mass center, distributed
among the group's particles in proportion to their current masses. Positive
`force` attracts the group toward a fixed point or attracts two groups toward
each other. Negative `force` repels them. It operates on particle centers;
spheres and oriented bodies receive no intrinsic torque.

```python
from matterweave import GroupPull

tether = GroupPull(.2, point=(0., 0., 0.), particles=(0, 1), axes='xz')
coupled = GroupPull(.2, particles=(0, 1), second_particles=(2, 3))
directed = GroupPull(.2, particles=(0, 1), second_particles=(2, 3),
                     direction=(1., -.5, 0.))
```

Let `C1` and `C2` be current mass centers and `P` the projection onto
`axes` (default `xyz`). For a tether, `d = P(C1 - point)`. For a coupled
pull, `d = P(C2 - C1)`. An automatic radial pull has `U = force * |d|`.
Its total force on the first group is `-force*d/|d|` for a tether and
`+force*d/|d|` for a coupling. The second group receives the opposite force.

An explicit `direction` is supported for coupled groups. Its active
projection is normalized to `n`, and `U = force * dot(d,n)`. The first
group receives `force*n`. This direction stays fixed in laboratory
coordinates. The point must be zero for coupled pulls. Mixed automatic
and fixed direction components are not provided.

`particles=None` follows all current particle IDs. Explicit groups use IDs,
not storage positions. Repeated IDs and missing owners are rejected. Empty
groups yield zero energy and force. Overlapping groups accumulate both
mass-weighted contributions. Coincident radial centers use zero force at
the cusp; an explicit fixed direction remains defined at coincidence.
An empty `axes` string disables all components for radial pulls.

Positions remain unwrapped and use no minimum image, including in tilted
cells. Group centers use local offsets to preserve small displacements at
large coordinates. Factored products retain finite force and energy across
small/large mass and length scales. Fixed-direction energy uses an exact
rational contraction before rounding, including cancellations between
individually overflowing products. Final nonrepresentable results fail.

The default `virial_mode='none'` excludes external cell work. With
`virial_mode='position'`, all nine Cartesian affine derivatives are retained.
For a tether the lever is `C1`; for a coupling it is `C2-C1`. The full
unprojected lever is required even when the force acts on fewer axes.

Run files accept `style: "group_pull"` and the same constructor fields,
including `force`, `point`, groups, `axes`, `direction`, `virial_mode` and
`max_atoms` (default one million). Both potential-list and potential-mapping
forms work. Checkpoints capture all parameters. Point, sphere and body
dynamics, thermostats, pressure control and variable-timestep protocols
retain exact continuation after the original input is removed.

## Manual and source conventions

The reference is LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`, specifically the
[smd manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_smd.rst)
and [fix_smd.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_smd.cpp).
The matched subset is `cfor`: tether, fully automatic coupled directions,
and fully fixed coupled directions, with optional `NULL` axes. The source
`R0` parameter does not enter its constant-force law. Constant-velocity
moving springs and accumulated pulling-work diagnostics are separate
functions and are not implemented by this model.

Native supplies the conservative potential explicitly; source `smd` has
no scalar potential output. Source divides by zero for a coincident
constant-force tether. Its automatic coupling retains a previous direction
below a distance of 0.001 (or its unnormalized initial placeholder);
native follows the actual direction at every
nonzero separation. Native also supplies complete coupled virial work:
source's coupled implementation does not tally that work. Matched source
controls exclude virial contributions; independent energy derivatives check
the optional native work. No source files or executables are modified.

Run the finished implementation benchmark:

```sh
PYTHONPATH=. python3 -m benchmarks.group_pull --lmp build/reference-extra/lmp \
  --out /tmp/group-pull-results
```

The [saved controls](../benchmarks/results/group-pull/README.md) retain matched
source inputs and outputs, independent 100-digit force/energy checks,
uniform-acceleration solutions, source coincidence audits, and complete
checkpoint continuations. Cartesian and all nine affine finite differences
also check forces and cell work in the unit suite.

See [group springs](group-spring.md) for harmonic radial restraints and
[attraction fields](attraction-field.md) for individual-particle attraction.
