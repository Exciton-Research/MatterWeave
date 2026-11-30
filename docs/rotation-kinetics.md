# Temperature after collective rotation removal

`rotation_kinetics` measures selected translational motion after removing
the group's mass-weighted drift and best-fit orbital rotation. Finite-body
intrinsic spin is excluded. The function is an immutable observation and
does not configure a thermostat.

```python
from matterweave import rotation_kinetics

result = rotation_kinetics(state, ids=(0, 1, 2, 3))
print(result.temperature, result.angular_velocity, result.tensor)
```

The selected unwrapped coordinates define the mass center and orbital
inertia. After an optional explicit per-owner velocity bias, the method
removes COM velocity, fits omega=I^+*L, and removes omega cross (r-COM).
The [collective rotation](group-rotation.md) relative eigenvalue rule
handles singular groups; eigen_tolerance defaults to 1e-12. rotation_rank
counts retained directions in this three-dimensional inertia fit; it does
not automatically change the temperature's DOF.

The result contains center_velocity, angular_velocity, rotation_rank,
full-owner streaming_velocities and a kinetics record. Selected residual
energy, temperature, tensor and full-owner thermal_velocities are also
available directly. Unselected streaming/residual rows are zero. Tensor
order is xx,yy,zz,xy,xz,yz, without the energy factor 1/2. The residual is
formed from centered velocities to preserve small fluctuations about
large common boosts; reconstructing it by subtracting the rounded streaming
field from raw velocities can lose those fluctuations.

Default extra_dof=dimension follows the actual source temp/rotate code.
It does not automatically subtract a further three rotational DOF.
Users may set extra_dof explicitly for their intended normalization, for
example six total removals for a full 3D rigid collective motion. Explicit
constraint_dof, boltzmann, selected/empty groups and zero/negative DOF follow
[kinetic analysis](kinetic-analysis.md). Constrained partial groups require
their own constraint count. Changing group inertia rank does not silently
change the denominator.

dimension=2 uses x/y translation and orbital rotation about z. Selected
coordinates must share a z plane. Source counts planar DOF but evaluates
all stored velocity components, relying on the simulation to keep them
planar; matched planar controls use zero z velocity. Native ignores unused
z velocity. Sphere/ellipsoid spin and orientations do not enter the fit.

Default max_atoms=1000000 bounds selected owners. The group inertia and all
reported fields must be finite and representable; failures raise ValueError.
The function retains every State field and does not update constraint or
contact history. [The example](../examples/rotation_kinetics.py) accepts
an optional JSON run file.

## Source and independent validation

Conventions follow pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_rotate.rst)
and [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_temp_rotate.cpp),
including default extra DOF and orbital-only group inertia. There are no
separate accelerator variants of this compute.

```sh
PYTHONPATH=. python3 -m benchmarks.rotation_kinetics --lmp /path/to/lmp \
  --out benchmarks/results/rotation-kinetics
```

The [benchmark](../benchmarks/rotation_kinetics.py) retains raw inputs,
screens and [results](../benchmarks/results/rotation-kinetics/results.json).
Controls cover particle shapes, groups, tilted/unwrapped cells, boosts,
explicit DOF, two dimensions, closed rigid-plus-radial fields and actual
SHAKE constraints. SHAKE equilibrium distances equal the supplied geometry,
so source startup does not change the inertia being compared. Independent
radial fields have residual energy 3*a*a for six unit masses and radial
speed a, across length units and boosts.

Separate nearly collinear source audits retain its dimensional determinant
threshold: changing length units changes which angular mode source keeps.
Their raw source temperatures and tensors match the predicted branch.
Native retains a consistent relative rank and removes the prescribed rigid
motion at each scale. These follow the same source group-omega convention
documented for [momentum correction](momentum.md).
