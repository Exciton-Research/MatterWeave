# Plain XYZ output and streaming input validation

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [format and import conventions](../../../docs/xyz-export.md).
Choose an unused output directory because files are created exclusively:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.xyz_export \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 128 matched source format controls
and 512 sampled configurations. Every case checks both default six-digit
and user-selected 17-digit source files, with buffered/direct writes;
point/sphere centers; orthogonal/tilted/partial/open cells; all/half groups;
and numeric types, explicit elements, arbitrary labels and type-label maps.
Native labels and full-precision coordinates equal the full-precision
source values exactly. Independently rounding native values to six
significant digits reproduces every default source coordinate. The maximum
source default rounding is 4.940e-6, separate from native precision.

A closed constant-velocity free-flight formula checks every source/native
sample independently; its maximum coordinate residual is 2.221e-15.
Sixty-four chemical-label controls also exercise streaming native imports.
Explicit source times are supplied to native comments and remain equal
as numbers; the source prints six fractional digits while native retains
full precision. Source input/data, screens, independent custom dumps,
both source XYZ variants and native output are retained for every case.

Thirty-two native controls export 288 center-coordinate snapshots across
all four particle shapes and all eight native ensembles. Streaming imports
recover coordinates exactly and explicitly initialize missing velocity,
charge, cell and finite-particle fields. An additional imported-coordinate
protocol exports nine snapshots and continues its saved checkpoint exactly
after deleting its original XYZ and JSON inputs. Archived copies preserve
their initial content. Its initial Morse energy is independently checked
against the closed pair expression.

The unit fixtures check exact ASCII rows, numeric/custom/chemical names,
variable counts, duplicate steps, explicit comments/time, limits,
exclusive creation, valid prefixes, lazy malformed-frame detection,
generator mappings and legacy selected-frame mass-mapping behavior.
CLI tests cover numeric/chemical cadence, shared extended XYZ element
names and failure before output creation when labels cannot be used.
The format is coordinate-only; full physical/ensemble restart is not
claimed for a plain XYZ file. Earlier prototypes remain under build.
No parent LAMMPS source was modified.
