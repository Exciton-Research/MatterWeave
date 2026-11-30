# Group dipole measurement

`dipole_moment` measures a group's charge and permanent dipole moments in
the laboratory frame. Charged groups receive a mass-center or geometric
center correction, so translating the group preserves its dipole. This
analysis uses the standard library and requires no electrostatic solver.

```python
from matterweave import dipole_moment

result = dipole_moment(state)
print(result.vector, result.magnitude, result.charge, result.center)

selected = dipole_moment(state, ids=(0, 2), center='geometry')
polar = dipole_moment(state, body_dipoles=((1, .1, .2, .3), (2, 0., 0., 0.)))
water = dipole_moment(state, charge_sites=tip4p_model)
```

The [example](../examples/dipole_analysis.py) reads a native JSON state or
measures a charged two-particle fixture:

```sh
python3 examples/dipole_analysis.py --out dipole.json
python3 examples/dipole_analysis.py --input polar.json --center geometry
```

## Charge correction and permanent moments

For selected particles, the result is

    Q = sum(q_i)
    M = sum(q_i * charge_position_i + permanent_moment_i) - Q * R

R defaults to the mass-weighted center of the selected atomic positions;
`center='geometry'` uses their arithmetic mean. Positions are unwrapped
State coordinates. No wrapping, periodic copies or minimum-image
reconstruction applies to the atomic charge sum. Thus image flags supplied
by an imported state affect the measurement. A singleton's atomic charge
contribution is zero. A neutral group's result is independent of the
chosen correction center. Changing the center for a charged group changes
M by minus Q times the center change.

`dipoles` supplies one laboratory vector per primary particle, including
unselected particles. Alternatively `body_dipoles` supplies rows
(type,mux,muy,muz), using the same finite-body and type conventions as
[permanent dipole forces](dipoles.md). State quaternions rotate these
vectors into laboratory coordinates. The two arguments are mutually
exclusive; neither is inferred from a force field. Charge and permanent
moments add together. Permanent moments may be supplied without charges.

`DipoleMoment` contains selected ids in primary order, the atomic correction
center, net charge, Cartesian vector and its nonnegative magnitude. The
empty selected group returns zero charge, center, vector and magnitude.
Default max_atoms=1000000 bounds the selected group. Invalid groups,
centers, moment arrays, missing body types and nonrepresentable results
raise ValueError. Dimensional weighted terms retain a tiny mass paired with
a large lever arm; their unnormalized total need not be representable.
Subnormal terms use exact binary fractions before rounding the mean.
Charges and individual
moment contributions must have representable sums and products.

## TIP4P charge positions

`charge_sites` accepts an existing `TIP4PCharges` model. Its explicit water
IDs and equilibrium distance, bond length and angle determine the implicit
M site. Only an oxygen charge moves; its atomic mass and its permanent
dipole remain attached to the oxygen. The charged-group correction center
always uses the original atomic positions, including when only oxygen is
selected. Both hydrogens can be outside the selected group; they still
determine that oxygen's site displacement. All referenced water IDs must
exist in State.

The displacement uses the closest hydrogen images and the model's fixed
linear site factor. It does not renormalize flexible bond lengths. Changing
only a hydrogen's unwrap flag therefore changes its own atomic charge
contribution, while preserving the closest-image oxygen-to-M displacement.
The model's electrostatic kernel is not evaluated. Analysis uses State's
current charges; it does not equilibrate or propagate them.

## Numerical conventions and validation

The definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_dipole.rst),
[base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_dipole.cpp)
and [TIP4P implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_dipole_tip4p.cpp).
No suffix versions of these computes are present in the pinned source.
The moment has units charge times distance, with permanent inputs in
those same units. There is no division by group size or cell volume.

The native calculation shifts atomic coordinates by a highest-mass owner
anchor (lowest ID on a tie), or the lowest ID for geometric centers,
forms the center within that local frame and sums q times center-relative
positions. TIP4P displacements are added as separate contributions. This
avoids subtracting two large raw charge moments after a common translation.
Magnitude uses hypot rather than squaring each component. Separate source
audits retain a translated charged group's cancellation error and source
magnitude underflow/overflow for components 1e-200 and 1e200. Native agrees
with the stored-coordinate analytic result and keeps both norms finite.
These audited differences are excluded from matched finite-control errors.

The [benchmark](../benchmarks/dipole_analysis.py) archives source inputs,
raw output and [results](../benchmarks/results/dipole-analysis/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.dipole_analysis --lmp /path/to/lmp \
  --out benchmarks/results/dipole-analysis
```

Matched controls cover neutral and charged groups, absent charges,
laboratory and rotated body moments, both correction centers, single and
empty selections, skew/unwrapped cells and TIP4P oxygen-only selections.
Particle sorting is disabled in source static controls, avoiding unrelated
spatial-sort limits in the large-box cancellation audit. Independent
checks use 100-digit raw charge sums and closed two-charge separations,
with reciprocal length/charge changes across 1e-200 through 1e200.
Point, sphere and body trajectories in four ensembles retain all selected
dipole fields exactly after checkpoint continuation.

[Chunk dipole controls](chunk-dipoles.md) also compare this group function,
including masses 1e-300 and 1e300 with a light-owner lever arm 1e300.
