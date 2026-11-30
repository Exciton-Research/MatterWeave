# Binary custom-dump validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [layouts and import conventions](../../../docs/binary-dump.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.binary_dump \
  --lmp /path/to/unchanged/lmp --out benchmarks/results/binary-dump
```

[results.json](results.json) records 112 unchanged-source paired binary/text
controls and 560 decoded frames. Four coordinate conventions span point,
sphere and ellipsoid files; orthogonal/restricted, partial/open and general
cells; periodic winding; and optional units/time metadata. General cells
cover point/ellipsoid source files, including nonzero origins and vector
rotations. Source computed quaternion fields retain their restricted basis.

Each binary import equals its paired text import exactly, including
positions, velocities, cell, masses, charges, shape/spin and source-to-native
rotation. Analytic initial input geometry provides an independent check.
Maximum initial velocity/cell/spin errors are 1.041e-17, 3.553e-15 and
4.441e-16. Maximum initial position error is 2.780e-13 in scaled-unwrapped
output. Source pack_xsu uses IMGMAX=512 arithmetic and loses low fractional
bits before either text or binary output; each control records its explicit
coordinate roundoff bound. No matched tolerance was loosened for parsing.

Twelve independent literal fixtures under independent-layouts cover little/
big endian, 32/64-bit timestep/count words and all three supported layout
revisions. They verify exact literal positions, velocities and integer
identity across four chunks, including empty chunks. Malformed-input tests
cover truncation, counts, limits, nonfinite values, nonintegral/oversized
integer properties, duplicate IDs and conflicting columns.

There are 113 exact continuations: one from each paired source file and
one deleted-input protocol. Native follow-up paths include the imported
finite-particle fields and scheduled heat. The protocol removes both its
binary source and JSON file before execution and preserves a nonaligned
stage boundary with a changed timestep. No parent LAMMPS source was modified.
