# Center-of-mass coordinate control

Recenter translates selected coordinates after drift and before evaluating
new forces. It leaves velocities and intrinsic spin/angular momentum intact:

```python
from matterweave import Recenter

control = Recenter.from_state(state, target=('initial', 3.2, None),
                              particles=(0, 2), shift_particles=state.ids)
```

The mass center uses the particles selection; None follows all current
owners. By default, those selected owners receive one common translation.
shift_particles supplies a different shifted group. None target components
leave an axis unchanged. Numeric components set the desired coordinate;
'initial' components use the captured reference_center. from_state captures
that reference from the supplied state. The direct constructor accepts an
explicit reference_center when initial components are present.

A common translation preserves relative coordinates within the shifted
group. It does not remove center velocity, change temperature degrees of
freedom or enforce a velocity constraint. A continuously forced group can
therefore gain velocity while its coordinates remain centered. Use the
existing momentum controls when a velocity correction is intended.

## Units, geometry and phase

units='box' is the native default. units='lattice' multiplies numeric targets
by the explicit positive lattice_spacing triplet. Source defaults to
lattice units; benchmark inputs always specify their units explicitly.
units='fraction' uses the current Cartesian bounding intervals of the cell,
following source recenter. In a tilted cell these are the bounding box,
rather than fractional lattice coordinates. Captured initial coordinates
remain physical Cartesian values regardless of units. Native cells have
origin zero; source data origins must be handled when importing coordinates.

Selection centers use unwrapped positions and current masses. An optional
native region selects current primary-coordinate members at the absolute
step. Moving-region expressions retain that clock across protocol stages
and checkpoints. The shifted group can be independent of this selection.
An empty current COM selection produces no action. A static empty shifted
group still reports the requested translation but moves no owners.

The initial frame is unchanged. Each completed step applies coordinate
operations in model order after translation/rotation drift and cell remap,
then evaluates new forces at the adjusted coordinates. Reflections share
that ordering. Thermostat/barostat final operations and scheduled velocity
operations retain their existing phases. Point, sphere, body and mixed
systems work over NVE, NVT, Langevin and all native pressure modes.
Body orientation/spin, radii, charges, contact history and unrelated owners
are retained by the coordinate operation. Source recenter advances centers;
its native body and dynamic-region combinations are checked separately.

RATTLE combinations and energy minimization are rejected. Recenter is a
driven coordinate operation without a conservative energy gradient or
cumulative work ledger; extended-energy reporting is disabled. Physical
energy and pressure remain available. These are measured at the adjusted
coordinates and current velocities.

## Snapshot response and arithmetic

response(state) returns the adjusted state, selected/shifted IDs, original
center, physical target, displacement and distance. apply(state) returns
only the adjusted state. This snapshot API also supports ad hoc corrections
outside MD. Reapplying a fixed center can leave rounding-level residuals
because each coordinate must remain a floating-point value.

Mass-coordinate contractions and their total-mass division are combined
before rounding. They retain a finite center when individual products or
the total mass exceed floating range. Position-plus-displacement sums
are likewise combined before rounding. The displacement magnitude uses a
scaled norm. Required centers, targets, displacement components/magnitude
and resulting coordinates must remain finite. max_atoms defaults to one
million. No hidden energy or heat accounting is inferred from a shift.

## JSON and continuation

```json
{"potentials": [{"style": "recenter", "target": ["initial", 3.2, null],
                 "particles": [0, 2], "shift_particles": [0, 1, 2, 3]}]}
```

When reference_center is omitted, read_run captures initial components
from the loaded input state. The resolved numeric reference is embedded
in the run/protocol specification. It persists across stage changes and
restart, including after deleting the original input. A new independent
input load captures a new reference, as from_state does. Source INIT is
captured by fix initialization; comparisons keep the same reference.

See the [input](../examples/recenter.json) and [runner](../examples/recenter.py).
The existing force/torque/contact/charge checkpoint phases retain exact
continuation. These are full checkpoints, rather than coordinate-file
restart claims.

## Source and independent validation

At revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [fix manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_recenter.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_recenter.cpp),
[mass-center calculation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp) and
[KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_recenter_kokkos.cpp).
The KOKKOS implementation was inspected but not run. It shares the raw
center contractions and squared displacement magnitude with the base path.

The [archive](../benchmarks/results/recenter/README.md) records 624 matched
source controls and 5616 frames, including point/sphere centers, multiple
selections/shift groups, all unit modes, masks, initial targets, unwrapped
winding, springs and matched NVT/NPT. Coordinates, velocities, forces,
energies, pressure and every shift report are checked. Forty-eight
independent checks include 100-digit mass-center translations and closed
spring-force kick recurrences. Thirty-five additional native runs cover
all shapes/ensembles, active MDR, dynamic charges and a deleted-input
absolute-region protocol. All 659 continuations are exact.

Matched source baths explicitly use the native 3N temperature DOF. NPT
uses one-element chains, dilation about the origin and MTK disabled.
Native partial-axis MTK uses its existing 3N correction convention; source
fix nh uses pdim*N for that correction. Those paths are not counted as
matched. Their earlier inputs/screens are retained, as are two separate
source range audits: overflowing raw mass contractions produce a source
NaN center while native centers the group; a finite 1e200 displacement
produces a source infinite squared-norm distance while native reports 1e200.
Native dynamic-region membership is current at its operation phase; source
dynamic group update timing is not claimed to match arbitrary group scripts.
