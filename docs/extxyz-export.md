# Extended XYZ trajectory export

ExtendedXYZWriter and write_extxyz write declared-column ASCII trajectories
with full double precision. They accept native State, NumPy Frame and
imported LammpsData snapshots:

```python
from matterweave import ExtendedXYZWriter

with ExtendedXYZWriter('trajectory.xyz', type_elements={1: 'C', 2: 'H'}) as output:
    for frame in frames:
        output.write(frame)
```

A file is created exclusively after the first complete frame has passed
validation. An existing file is preserved. A later invalid frame leaves
the previously written prefix intact. Closing is idempotent; writing after
close and successful contexts without any frames are errors. Each frame
can change its atom count, cell, property set and step. Duplicate steps
are supported, including protocol boundaries.

## Columns, species and precision

Every frame declares species, row ID, numeric type, mass, unwrapped position,
velocity and charge. Forces are included when supplied explicitly or
available in a Frame. Real values use 17 significant digits. Cell vectors
and periodic flags are written directly, avoiding cancellation in bounding
intervals. An open snapshot can omit the cell; its pbc flags are all false.
There is no origin shift, wrapping, unit conversion or bond inference.

Unknown species are X. This makes no chemical assignment: numeric type and
mass remain in separate columns. type_elements maps positive native types
to explicit one- or two-letter symbols. Imported coordinate data retain
their available element symbols unless a mapping is supplied. A supplied
mapping must cover every exported type. Several numeric types can share a
symbol because the file also stores numeric types and per-owner masses.

Default IDs are sequential and one-based, matching native dump output.
With preserve_ids=True, positive 64-bit State IDs are retained. Readers
sort by ID, so a reordered source State returns in sorted order. NumPy
Frame rows always receive sequential IDs. Run-file imports subsequently
map owners to native dense rows and start a new MD clock.

velocities=False, forces=False or masses=False omit those optional source
fields. Missing velocities import as zero. Missing masses require an
explicit mass_by_element mapping when reading. Forces are reference
columns, rather than force caches used to advance MD.

Optional time, potential_energy and pressure can be passed to write.
Frame potential energy and pressure are used automatically when available.
Time is never inferred from a step and timestep, since protocols can
change their timestep. Stress stores the symmetric pressure tensor in
nine-component row-major order, following source extxyz output. All
metadata remain in the caller's units. They are reference values, rather
than implicit thermostat or barostat settings.

## Native physical fields

The Matterweave_state=1 header marks native snapshot extensions. It
allows the reader to reconstruct these declared properties:

| Snapshot data | Property columns |
| --- | --- |
| Sphere geometry and spin | radius:R:1, omega:R:3 |
| Body geometry and orientation | semiaxes:R:3, quat:R:4, angmom:R:3 |
| Dynamic charge velocities | charge_velocity:R:1 |
| Removed degrees of freedom | Matterweave_removed_dof header integer |

Quaternion order is w,x,y,z; angular momentum and spin use the world
frame. Body and sphere fields must appear in complete groups. General
lattices rotate positions, velocities, spin, world angular momentum and
body orientation into native axes. Stored reference property columns
retain their original file basis. Unmarked legacy files keep the existing
reader behavior: similarly named arbitrary properties remain reference
data and do not silently create finite particles. Unsupported native
extension versions are rejected.

These extensions retain instantaneous physical geometry and velocities.
Contact history, topology, model parameters, ensemble variables, force
caches and heat ledgers belong in a checkpoint. Imported coordinates
initialize fresh dynamics and ensemble variables. The benchmark compares
identical fresh starts, then checks exact checkpoints of those imported
runs. It does not claim that a coordinate file resumes the prior ensemble
phase. A separately saved protocol checkpoint continues its complete
embedded workflow after deleting the original coordinate and JSON inputs.

Limits default to 1,000,000 atoms, 10,000,000 declared values and
268,435,456 bytes per frame. All values and metadata must be finite and
complete. Validation precedes each write.

## Command line and examples

```sh
PYTHONPATH=. python3 -m matterweave --input examples/extxyz_export.json \
  --backend numpy --pressure --dump trajectory.xyz --dump-format extxyz --dump-every 3
```

The initial frame, absolute cadence and final completed frame are retained,
including duplicate protocol boundaries on the cadence. Scalar and NumPy
runs use the same writer. CLI species default to X. The shared --dump-elements NAME ... option maps
types 1,2,... to explicit chemical symbols; the Python API accepts
type_elements and preserves available imported element metadata.
See the [input](../examples/extxyz_export.json) and
[runner](../examples/extxyz_export.py). Choose a new output filename.

## Source and independent validation

At revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026),
references are the [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[output controls](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
[extxyz implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-DUMP/dump_extxyz.cpp) and
[XYZ base writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_xyz.cpp).

The [archive](../benchmarks/results/extxyz-export/README.md) compares all
eight source velocity/force/mass options across periodic, partial, open
and tilted cells. Independent full-precision custom dumps supply the
source values; native exports retain them exactly, and source extxyz
values equal their separately computed six-significant-digit rounding.
The known input cell supplies authoritative cell vectors, since converting
custom-dump bounding intervals can introduce a rounding ulp. Source
extxyz's six-digit cell formatting is kept separate from native precision.
Direct analytic Morse energies and forces check the exported coordinates.
Native checks cover all particle shapes/ensembles, charge velocities,
changing cells/counts, literal general-basis rotations and deleted-input
protocols. Source default six-digit output is not treated as a native
precision loss.
