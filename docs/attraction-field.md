# Constant-magnitude attraction to points, lines and planes

`AttractionField` applies a constant-magnitude force toward a fixed target,
with an inactive inner region. None target components remove coordinates,
so a full point, an axis-aligned line or a plane can be selected. The
field supports serial and array evaluation, finite particles, conservative
energy, minimization, optional cell work and exact ensemble continuation.

```python
from matterweave import AttractionField, evaluate

field = AttractionField(magnitude=.4, point=(.1, .2, .3), dead_zone=.8)
plane = AttractionField(.4, point=(None, 2., None), images='none')
result = evaluate(state, (field,), virial=True)
print(result.energy, result.forces, field.total_force(state))
```

For each selected primary center, project displacement onto active axes
and use the configured image convention. With distance r and cutoff d,

    energy_i = magnitude * max(r-d, 0)
    force_i = -magnitude * displacement / r   when r > d
    force_i = 0                              when r <= d

Magnitude is finite and signed. Positive values attract, negative values
repel. The dead zone is finite and nonnegative. The energy is continuous
at its boundary; the force has the source's zero value exactly at that
boundary. Coincident centers and an all-None target have zero energy and
force. Magnitude zero is inactive after validating membership. There is
no mass factor, and finite particle size, orientation and spin do not
enter the field; it supplies no own-particle torque.

`particles=None` follows all current State owners. Explicit IDs select a
fixed set of distinct known owners. Order and masses can change; missing
selected IDs raise ValueError. Empty selections are valid. The default
max_atoms=1000000 bounds the selected group and explicit input sequence.
`total_force(state)` returns the sum of owner forces; that sum must fit
even when the individual owner forces fit separately.

## Images, cell work and runs

Default images='nearest' uses the closest periodic image of a full point
in any Cell. Projected line/plane targets support nearest images in
orthogonal cells. For projected targets in a tilted periodic cell, use
images='none': this keeps unwrapped world coordinates and excludes every
None axis consistently. A nearest-image projected target in a tilted
periodic cell raises ValueError. This avoids the source convention where
image folding can reintroduce forces on explicitly excluded coordinates.
Nonperiodic cells and images='none' support all target projections.

Native orthogonal images use finite remainders without forming a large
coordinate/length quotient. At an exact half-box tie the nearest branch
uses the remainder tie convention. Tilted full-point images use Cell's
closest-lattice search. The field is nondifferentiable at image ties;
source and native can select different equal-distance force directions.

Default virial_mode='none' excludes the field from pressure, matching
source drag. With 'position', unwrapped fields use sum position_i outer
force_i. Nearest-image point targets instead use the owner position minus
its chosen lattice-image shift: periodic copies of the fixed target move
with the cell while the original target stays fixed in world coordinates.
The resulting tensor can be nonsymmetric, and all nine components are
retained. Native energy always contributes to potential/extended energy
and minimization. At enabled directional projections, full affine work
is available for unwrapped fields; nearest periodic projected fields
retain the orthogonal-cell restriction during cell changes too.

The run-file style is attraction_field:

```json
{
  "style": "attraction_field",
  "magnitude": 0.4,
  "point": [0.1, 0.2, 0.3],
  "dead_zone": 0.8,
  "images": "nearest",
  "virial_mode": "position"
}
```

Both potential forms and staged protocols work. Checkpoints embed all
parameters and IDs, so the original input can be removed after loading.
See the [Python example](../examples/attraction_field.py) and
[runnable input](../examples/attraction_field.json).

```sh
python3 -m matterweave --input examples/attraction_field.json \
  --backend numpy --pressure --checkpoint saved.npz
```

## Source references and validation

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [drag manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_drag.rst)
- [base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_drag.cpp)
- [minimum-image conventions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/domain.cpp)
- [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_drag_kokkos.cpp)

Source drag supplies forces and their global three-vector, but no energy,
virial or minimization force. Native conservative energy and minimization
are extensions. Source negative cutoff values are accepted and can create
nonfinite forces at coincidence; native rejects them. Both source
variants form a raw squared norm and magnitude/r prefactor. Native hypot
and factored force components retain finite results when those earlier
operations underflow or overflow.

The base source uses sequential Cartesian/tilt folding, with a 16-box
minimum-image limit. Its chosen tilted image need not be closest. KOKKOS
uses a single fold per dimension; it was inspected but not executed in
these controls. Native permits distant target images, finds the actual
closest tilted full-point image and documents half-box tie behavior.
Unrepresentable displacement, radius, energy, owner force, total force
or requested virial entries raise ValueError.

The [validation archive](../benchmarks/results/attraction-field/README.md)
retains matched source force totals, owner forces and trajectories, raw
inputs/output, separate numerical/image audits, 100-digit energy/force
checks, exact constant-acceleration limits, a known dead-zone minimum
and twelve exact ensemble continuations. Unit tests check Cartesian and
all nine unwrapped affine derivatives, periodic cell work, exhaustive
closest-image candidates, boundary conventions, finite representations,
ID/mass ordering and staged JSON continuation after deleting its original
file. Source energy agreement is not claimed because it has no energy
output for this fix.
