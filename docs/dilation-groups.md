# Selecting which particles follow cell dilation

Every native NPT settings class accepts `dilate_particles`, a tuple of
zero-based particle rows. The default `None` remaps all centers with the
cell. An empty tuple remaps none; an explicit full selection reproduces
the default trajectory and energy exactly. Selections are fixed for a stage.

```python
from matterweave import AxisNPT

ensemble = AxisNPT(.5, .001, .2, 1., axes=('x','y'),
                   dilate_particles=(0,2,4))
```

Run files put `"dilate_particles":[0,2,4]` inside the `npt` object.
Only the affine position remaps are selected. All particles still drift,
receive forces, and participate in the velocity thermostat and global
pressure. Omitted particles are not frozen. Cell motion retains the origin
as its fixed point; selected centers preserve fractional coordinates during
each remap. Ellipsoid orientations and sphere radii are not affinely strained.
The existing pressure-induced velocity scaling still applies to all particles.

Partial remapping changes pair separations differently from global affine
work, so the ordinary NPT extended energy is not a conserved quantity.
Frames report `extended_energy=None` for a proper subset. This matches the
scope of LAMMPS `fix npt ... dilate group`, rather than adding a new equilibrium
ensemble. Normal and shear pressure targets remain global. Chains, ramps,
selected shear generators and individual normal controls can be combined
with the selection. RATTLE remains incompatible with NPT.

All five pressure modes support points, spheres and ellipsoids, with exact
checkpoint continuation including from step zero. Invalid, duplicate and
out-of-range rows fail before integration. Tests check analytic remapping
of stationary particles, the full-selection limit, finite particles,
thermostat chains and target ramps.

The [benchmark](../benchmarks/dilation_groups.py) runs empty, partial and
full selections in each mode with constant and ramped targets against
serial LAMMPS. All 30 trajectories and midpoint continuations pass; the
documented triclinic splitting differences remain in raw comparisons.
[Measurements and reproduction](../benchmarks/results/dilation-groups/README.md).

References consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [`dilate` manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
and [`FixNH::remap`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp).
