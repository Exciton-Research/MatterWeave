# Fixed-atom CHARMM DCD records

The DCD reader now accepts fixed-atom trajectories. The first frame stores
all particle coordinates; later frames store only the free rows, whose
one-based indices follow the atom-count header. Imported snapshots always
contain complete coordinates in file order, retaining fixed rows from the
first frame. Free-row indices may appear in any distinct valid order.
Both byte orders, optional changing cells and an empty free-row list are
supported.

```python
from matterweave import write_dcd, iter_dcd, read_dcd_header

write_dcd('compact.dcd', frames, fixed_ids=(10, 30), interval=2)
header = read_dcd_header('compact.dcd')
print(header.fixed_atom_count, header.free_atom_indices)
for snapshot in iter_dcd('compact.dcd', masses=12.011):
    print(snapshot.state.positions)
```

## Writing and identity

DCDWriter and write_dcd accept fixed_ids, defaulting to the empty tuple.
These are the exported particle IDs, independent of their storage order.
Output follows sorted IDs, and the free-row list follows that order.
Unknown, repeated or noninteger fixed IDs are rejected before creating the
first output frame. Leaving fixed_ids empty preserves the previous format
and coordinate bytes.

Each exported fixed coordinate must remain equal to its first-frame value
at float32 precision. A changed fixed row raises ValueError before the
frame is appended or header counts change. A sub-resolution change that
rounds to the same float32 value is accepted. Nonfinite or unrepresentable
coordinates remain invalid. Byte-order, cadence, explicit metadata,
exclusive creation and valid-prefix rules follow [DCD trajectories](dcd.md).

If every row is fixed, subsequent coordinate records and the free-index
record contain zero payload bytes. Unit-cell records remain independent
and can change. With unwrap=False, fixed checks apply to the coordinates
after wrapping in the current cell; a change of cell can therefore make
a previously fixed exported coordinate invalid.

Header fixed_atom_count reports the number of retained rows.
free_atom_indices reports zero-based file rows in their stored order.
An empty tuple means either no compressed list or no free rows; distinguish
these cases with fixed_atom_count. File rows are separate from any supplied
particle IDs or template metadata.

## Importing into a simulation

Existing read_dcd, iter_dcd and system.format='dcd' inputs reconstruct fixed
rows automatically, including selection of a later frame. Template sorting,
static metadata, coordinate-origin subtraction, cell reconstruction and
zero imported velocities retain their existing meanings. A frame selection
reads the initial full coordinates before reconstructing later frames.
Returned snapshots own immutable coordinate tuples.

Fixed-atom records describe coordinate compression. Import does not create
a force or velocity constraint in a new simulation. Supply the desired
[static force modifier](projected-minimization.md) or other explicit model
when appropriate. DCD remains a coordinate format and does not carry the
complete phase required for an exact simulation checkpoint.

The [example](../examples/dcd_fixed.py) writes a compact trajectory and a
run input that imports its last frame:

```sh
PYTHONPATH=. python3 examples/dcd_fixed.py --out build/fixed-example/fixed.dcd
PYTHONPATH=. python3 -m matterweave --input build/fixed-example/fixed.json \
  --backend numpy --pressure --checkpoint build/fixed-example/state.npz
```

Imported state is normalized before protocols/checkpoints are saved, so
neither the compressed DCD nor its input JSON is needed for continuation.
Malformed fixed counts, duplicate/out-of-range free rows, mismatched record
sizes, truncated first/partial frames and unsupported extension flags fail.
The existing max_atoms limit also applies before allocating index arrays.

## References and validation

The fixed-index and first/full versus later/partial layout follows the
[VMD DCD reader](https://www.ks.uiuc.edu/Research/vmd/plugins/doxygen/dcdplugin_8c-source.html),
revision 1.88, read_dcdheader, read_fixed_atoms and read_dcdstep. The pinned
LAMMPS [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst) and
[writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-DUMP/dump_dcd.cpp) at revision
06428256f980b63d014d81b9ad973a6141976a1b write full coordinate frames;
fixed-row compression is the native extension here. The VMD executable was
not run.

The [archive](../benchmarks/results/dcd-fixed/README.md) retains 54 unchanged
source DCD controls, 306 matched frames and 108 native files spanning both
byte orders. All reconstructed coordinates agree exactly with source
float32 values and analytic ballistic coordinates. Eight independent binary
fixtures cover unsorted free rows, all-fixed frames and cell presence.
Six deleted-input protocol continuations reproduce their remaining phase
and pressure exactly. Tests also retain writer-prefix behavior, byte-
identical uncompressed defaults, template identity, immutable frames,
float32 fixed-coordinate checks and malformed-file limits.
