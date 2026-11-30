# Snapshot momentum correction

`momentum_correction` removes selected center-of-mass velocity components
and optional orbital rotation from a State. `remove_momentum` returns
just the corrected State. Both use the standard library and preserve
particle spin and every field except selected translational velocities.

```python
from matterweave import momentum_correction, remove_momentum

state = remove_momentum(state)
result = momentum_correction(state, linear=(1, 0, 1), angular=True, rescale=True)
print(result.removed_center_velocity, result.removed_angular_velocity)
print(result.kinetic_before, result.kinetic_after)
state = result.state
```

The [example](../examples/momentum.py) corrects a closed translating rotor
or a native JSON state:

```sh
python3 examples/momentum.py --angular --out corrected.json
python3 examples/momentum.py --input fluid.json --linear 1 1 0 --rescale
```

## Selected linear and orbital motion

Default linear=(1,1,1) subtracts the selected group's mass-weighted center
velocity in each Cartesian direction. Individual flags disable that
component's correction. angular=True additionally subtracts omega cross r,
where r is the unwrapped displacement from the group's mass center and
omega solves the orbital inertia problem. For angular correction alone,
set linear=(0,0,0). With angular=False, all-zero linear flags are a no-op.

Only selected ids change. Empty selections return the original State and
zero diagnostics. The mass center and orbital solve use selected particles
only. Positions remain unwrapped; minimum-image lever arms are not used.
Radii, quaternions, spin angular velocities, angular momenta, charges,
contact history and other State fields are preserved. Consequently the
orbital angular momentum can be removed while intrinsic finite-body spin
remains nonzero, matching source momentum removal conventions.

The angular solve uses [group rotation](group-rotation.md) with
intrinsic=False. Default eigen_tolerance=1e-12 is relative to the largest
principal moment, independent of mass/length units. Zero retains every
positive computed mode. Linear groups use the minimum-norm solution;
rotation about their own line is not observable. A singleton has no
orbital rotational mode. The angular calculation requires representable
orbital moments and the finite total mass required by group_rotation.
Linear correction uses scaled weights without requiring that total mass
to fit in a float.

## Energy rescaling and returned diagnostics

Optional rescale=True multiplies all selected translational velocity
components after projection by sqrt(old_kinetic/new_kinetic). This restores
the selected translational kinetic energy when a nonzero velocity field
remains. It also scales directions excluded from linear removal, following
the source fix. Spin energy is unchanged. The factor is evaluated through
binary exponents, so the intermediate energy ratio need not fit in a float.

If the corrected kinetic energy is exactly zero, velocities remain zero
and rescale_factor stays one. A removed pure drift or rigid rotation does
not supply a remaining direction in which to restore its energy. If a
small nonzero field remains, rescaling can amplify it substantially;
the operation imposes no arbitrary near-zero energy cutoff.

`MomentumCorrection` contains state, selected ids,
removed_center_velocity, removed_angular_velocity, rescale_factor,
kinetic_before and kinetic_after. The removed velocity diagnostics describe
the projection before optional rescaling. Kinetic fields contain
translational energy only. Numerical momentum residuals are at floating
precision, rather than an assertion of exact zero bits.

This is one explicit snapshot correction, not a scheduled integration
fix. Use [MomentumControl](momentum-control.md) for scheduled integration corrections.
It does not project molecular velocity constraints afterward. A common
translation or rigid rotation preserves constraints when all affected
particles participate; cutting a constrained cluster with a subgroup
selection can require a subsequent constraint projection.

Default max_atoms=1000000 bounds selected particles. Invalid flags, groups,
relative eigenvalue tolerances and nonrepresentable corrected values raise
ValueError. Spin and unselected rows are unchanged even during rescaling.

## Stable centering and source differences

Velocity centering uses local differences for a large common boost, and
direct weighted sums when strong cancellation and disparate stored
magnitudes make that representation more accurate. This preserves small
independent thermal rows alongside large canceling velocities. The same
centering helper is used by COM [kinetic analysis](kinetic-analysis.md) and
[spatial profiles](profile-kinetics.md). It also handles opposite large
velocities whose raw reference difference overflows while their centered
moments remain representable. The choice changes arithmetic, not the
physical mean or a mode-removal threshold.

Conventions follow the pinned
[momentum manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_momentum.rst),
[velocity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst),
[momentum fix](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_momentum.cpp),
[velocity zero implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp)
and [group angular solve](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp).
The [KOKKOS fix](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_momentum_kokkos.cpp)
uses the same source angular solver and energy-ratio expression.

Separate source audits retain two differences. Its dimensional determinant
threshold selects different angular modes after changing length units in
a nearly linear group; native retains a consistent relative rank. The
source sqrt(old/new) expression overflows for finite energies near 2e300
and 1e-300, producing nonfinite velocities, while native obtains the finite
factor 1.41421356e300 and restores the energy. The latter source fixture
uses a binary-exact box and integer positions so coordinate remapping
roundoff cannot introduce a larger residual mode. An empty native selection
is a defined no-op, whereas a static empty source fix group is rejected.

## Reproducible validation

The [benchmark](../benchmarks/momentum.py) retains source decks, before/
after velocity and spin dumps, native corrections and
[results](../benchmarks/results/momentum/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.momentum --lmp /path/to/lmp \
  --out benchmarks/results/momentum
```

Matched controls cover every linear mask, angular and rescale choices,
groups, unequal masses, skew/unwrapped coordinates and point/sphere/body/
mixed particles. A source fix performs one correction at the end of its
single step, with no integrator, so positions remain fixed. Independent
checks use a 100-digit full-rank inverse and projection, exact closed
rotors, retained tiny thermal rows and a 100-digit square root of the
otherwise overflowing energy ratio. Twelve native ensemble continuations
produce identical corrected snapshots and diagnostics after restart.
