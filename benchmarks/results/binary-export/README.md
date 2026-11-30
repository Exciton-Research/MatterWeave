# Binary custom export validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [export fields, precision and metadata](../../../docs/binary-export.md).

```sh
PYTHONPATH=. python3 -m benchmarks.binary_export_reference \
  --source-root /path/to/lammps --out build/binary-export-reader
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.binary_export \
  --converter build/binary-export-reader/build/binary2txt \
  --out benchmarks/results/binary-export
```

[results.json](results.json) records 40 controls and 361 frames, exported in
both byte orders to 80 files. The unchanged source binary2txt converter
reads the host-byte-order file independently. Its headers, frame/owner
counts, columns and full-precision cells agree. Its six-significant-digit
numeric text agrees exactly with expected rounded source values. This
converter format quantization is recorded separately and does not measure
binary precision loss. Native imports reproduce all physical snapshot
fields exactly in both byte orders. The converter executable hash is
embedded in results.json; the builder and pinned source identify its code.

Thirty-six trajectories cover points/spheres/ellipsoids, NVE/NVT/Langevin
and all pressure modes; tilted/partial/open cells; large winding; and
velocity-dependent force caches across scheduled heat impulses. Three
further native trajectories cover growing MDR radii, dynamic charges and
a staged timestep change with duplicate boundary steps. A variable-count
snapshot sequence tests changing owner counts and repeated steps.
There are 39 exact integration continuations; the variable-count sequence
is a format test without a trajectory checkpoint claim.

The initial bounding-interval export lost one bit in a mixed-sign-tilt
cell length. Its raw files/screens remain under before-vector-cells.
The finished exporter writes tilted lattice vectors directly through the
source general header, preserving the exact native cell. A permanent test
covers that cell. Units, explicit times, optional force columns, finite
spin/orientation fields, chunking, exclusive file creation and valid-prefix
retention are also checked. No parent LAMMPS source was modified.
