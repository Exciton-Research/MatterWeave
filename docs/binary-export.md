# Binary custom trajectory export

BinaryDumpWriter streams native snapshots or array Frames to a revision-two
LAMMPS custom binary file. write_lammps_binary_dump writes an iterable:

```python
from matterweave import BinaryDumpWriter, write_lammps_binary_dump

with BinaryDumpWriter('owners.bin', chunk_atoms=1024) as writer:
    for frame in frames:
        writer.write(frame)
write_lammps_binary_dump('owners-big.bin', frames, endian='big')
```

Files are created exclusively on the first valid frame. Existing files
are retained. A malformed first frame creates no file; an invalid later
frame leaves the valid prefix intact. close is idempotent, writing after
close raises ValueError, and a successful empty context is rejected.
An explicit cell is required, from State.cell, Frame settings or write's
box argument. No box or particle mass is inferred from coordinates.

## Physical fields and precision

Every frame includes id, type, mass, unwrapped Cartesian positions,
velocities and charge, including zero charges. Array Frame forces are
included automatically; write(state,forces=...) supplies explicit forces
for a snapshot. Without forces, force columns are omitted. Spheres add
current radius and spin. Bodies add full shape diameters, quaternion and
world angular momentum. Point/body mixtures retain their shape rows.
Frame force columns retain the integrator's reported cached phase; the
writer does not reevaluate forces at post-impulse velocities.

All numeric properties use doubles. Default IDs are one-based row numbers,
as for native text dumps. preserve_ids=True instead retains distinct
positive State IDs up to 2^53-1; Frame owners remain one-based. Readback
sorts positive IDs. Particle counts and properties may change between
frames. Duplicate steps, irregular intervals and changing cells are
supported. Nonnegative steps must fit a signed 64-bit word.

Orthogonal cells use the orthogonal header. Tilted cells use the supported
general lattice-vector header with origin zero and vectors already in
the native restricted basis. This stores lengths and tilts directly,
avoiding a one-bit loss that can arise when lengths are reconstructed
from bounding intervals for mixed-sign tilts. Existing boundary flags
are retained as pp/ff. No coordinate rotation is introduced by this export.

Raw double fields and cell vectors round-trip exactly through the native
[binary importer](binary-dump.md) in the validated configurations.
Quaternion normalization follows State conventions. This trajectory is
not a simulation checkpoint: contact memory, charge velocities, constraints,
bath/piston state and interaction definitions require a native checkpoint.
The writer exports physical snapshot fields rather than arbitrary extra
columns retained in an imported BinaryDumpData.values table.

## Metadata and bounds

endian is little or big. Optional units is an explicit printable ASCII
name, recorded in the first frame and inherited on readback. No physical
unit conversion is performed. write(...,time=value) records an explicit
finite time for that frame; omitted time remains unknown. The writer does
not infer elapsed time from a step when protocol timesteps can change.
Default output has no asserted physical unit style or time.

chunk_atoms defaults to 65536. Each frame groups complete rows into source
processor-style chunks, with at least one chunk. Default max_atoms=1000000
and max_values=10000000 bound a frame. Properties, shapes, row counts,
identities and bounds are validated before a frame is written. The writer
retains one bounded frame in memory and streams the trajectory length.
It emits revision two with 64-bit timestep/count words; legacy binary
layouts remain import options, without a legacy exporter.

## Command line and examples

```sh
PYTHONPATH=. python3 examples/binary_export.py --out owners.bin
PYTHONPATH=. python3 -m matterweave --input examples/binary_export.json \
  --backend numpy --dump owners-cli.bin --dump-format binary --dump-every 3
```

See the [runner](../examples/binary_export.py) and
[input](../examples/binary_export.json). Command-line export works for both
the standard-library and NumPy engines, existing finite-particle and
pressure paths, staged protocols and resumed runs. It follows native text
cadence: initial frame, scheduled absolute steps and the final completed
frame even when off cadence. Protocol boundary frames may repeat a step.
Command-line export omits unknown physical time and unit labels.

## Independent source validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[header/chunk writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp),
[format constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.h) and
[unchanged converter](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/tools/binary2txt.cpp).

The [builder](../benchmarks/binary_export_reference.py) compiles the unchanged
source converter with an out-of-source CMake project:

```sh
PYTHONPATH=. python3 -m benchmarks.binary_export_reference \
  --source-root /path/to/lammps --out build/binary-export-reader
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.binary_export \
  --converter build/binary-export-reader/build/binary2txt \
  --out benchmarks/results/binary-export
```

The [archive](../benchmarks/results/binary-export/README.md) records 40 source
converter controls, 361 exported frames and 80 binary files. Both byte
orders preserve native fields/cells exactly. The unchanged converter,
executed for its host byte order, reads every header/chunk and writes
numeric values with its fixed six-significant-digit format. Its output
matches the independently expected rounded values exactly. This known
converter text rounding is separate from full-precision binary readback.
Thirty-nine exact continuations cover all shapes/ensembles, current MDR
radius, dynamic charges and a changing-timestep protocol. Variable-owner
snapshot sequences check format support without claiming an integrator
that changes particle count.
