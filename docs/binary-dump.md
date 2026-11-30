# Binary LAMMPS custom-dump import

read_lammps_binary_dump reads one frame; iter_lammps_binary_dump streams
frames from a binary custom dump:

```python
from matterweave import read_lammps_binary_dump, iter_lammps_binary_dump

sample = read_lammps_binary_dump('owners.bin', frame=4)
state = sample.state
print(sample.header.columns, sample.header.units, sample.header.time)
for sample in iter_lammps_binary_dump('owners.bin'):
    print(sample.state.step, sample.state.positions)
```

The import follows the existing [text custom-dump rules](system-import.md):
positive atom IDs are sorted, source origins are subtracted, image flags
unwrap wrapped coordinates, and general cells/vectors are rotated into
the native restricted basis. Complete Cartesian/scaled wrapped/unwrapped
triplets are supported, as are charges, molecule IDs, sphere radii/spin
and ellipsoid shapes/quaternions/angular momenta. Mass columns are required
unless mass_by_type supplies every type; explicit masses override columns.
No force style or topology is inferred from coordinates.

## Binary layouts and metadata

Revision-two DUMPCUSTOM headers carry column names, an endian marker,
optional unit style and optional simulation time. Endian auto-detection
accepts both little- and big-endian files. Unit style is retained across
later frames whose unit string is omitted, as in source output. Time and
units are metadata; no unit conversion or thermostat state is inferred.

Legacy records without magic require explicit endian='little' or 'big'
and columns in file order. Revision-one magic headers require explicit
columns. bigint_bytes defaults to eight, as in current SMALLBIG/BIGBIG
builds; four explicitly selects the older 32-bit timestep/count layout.
Column count must match the supplied/embedded names. An explicit column
list for revision two must agree with its embedded list. Unknown magic,
revision and cell flags are rejected rather than guessed.

Each frame assembles every processor chunk, including empty chunks, and
checks the final declared atom count. Single combined files and an
individual processor file containing its full declared local rows can
be read. The importer does not discover or merge a `%` file collection.
Empty-owner frames cannot form a native State and are rejected.

Binary custom values are doubles, including IDs and integer properties.
IDs, types, molecule IDs and image flags must be integral and within
2^53-1 in magnitude. Rejecting larger values avoids pretending that an
already rounded source double retains an exact integer identity. Native
State additionally checks positive IDs/types/masses, distinct IDs and
consistent finite-particle metadata. All numeric custom properties must
be finite, including fields not used to construct State.

BinaryDumpData extends LammpsData. Its header is BinaryDumpHeader with
step, atom_count, columns, units, time, endian, revision, bigint_bytes,
chunks, cell_kind, boundary and raw bounds. values preserves every numeric
column, sorted by original atom ID, in the original source basis. Those
raw rows keep source coordinates and computed properties; State contains
the converted native fields. source_to_native records the basis rotation.
orientation_frame follows the text reader: restricted by default for
source computed quaternion columns; general explicitly requests rotation
of world-frame quaternion data.

Default limits are max_atoms=1000000, max_values=10000000,
max_columns=256, max_chunks=1000000 and max_header_bytes=1048576 per
header string. Counts are checked before reading large payloads. Truncated
headers/chunks, mismatched row lengths, invalid metadata and exceeded
limits raise ValueError. Memory is bounded per frame, rather than by the
trajectory length. Files are uncompressed binary custom dumps.
[BinaryDumpWriter](binary-export.md) provides the corresponding native
full-precision trajectory export.

## Native inputs and continuation

Run files accept system.format='lammps_binary_dump', file, frame and the
reader options above. As for text coordinate imports, system import starts
a new native trajectory clock; the standalone reader retains the source
step and time. Imported physical fields and all interaction/ensemble
settings are embedded in checkpoints. Continuation works after removing
the original binary file and JSON input.

The [input](../examples/binary_dump.json) and
[inspector](../examples/binary_dump.py) use the retained source benchmark
file. Generate the archive with the command below before using them in
a checkout that does not include validation outputs.

```sh
PYTHONPATH=. python3 examples/binary_dump.py
PYTHONPATH=. python3 -m matterweave --input examples/binary_dump.json \
  --backend numpy --pressure --checkpoint imported.npz
```

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[format constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.h),
[headers and numeric chunks](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp) and
[reference converter](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/binary2txt.cpp).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.binary_dump \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/binary-dump
```

The [archive](../benchmarks/results/binary-dump/README.md) records 112 paired
unchanged-source binary/text controls and 560 decoded frames. Converted
binary and text states agree exactly. Analytic input geometry, velocities,
cells and spin/orientation provide independent checks. Twelve separately
constructed layout fixtures cover both byte orders, both integer widths,
legacy/revision-one/revision-two records and empty/nonempty chunks.
There are 113 exact native continuations, including a staged run after
removing its source files. These are format/import comparisons; they do
not claim that an imported coordinate frame is a LAMMPS binary restart.
