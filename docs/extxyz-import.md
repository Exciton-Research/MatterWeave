# Extended XYZ import

`read_extxyz(path, frame=0, ...)` selects a zero-based frame;
`iter_extxyz(path, ...)` streams all frames. Both use the standard library.
Run files select `system.format:"extxyz"`. Declared `mass:R:1` values can
supply per-particle masses; `mass_by_element` explicitly overrides or supplies
selected element masses. No element mass table or unit conversion is inferred.

```json
"system":{"file":"trajectory.xyz", "format":"extxyz", "frame":1,
          "type_by_element":[["C",1],["H",2]]}
```

The required `Properties` declaration contains distinct `name:type:width`
triplets, with positive widths and `S`, `I`, `R` or `L` types. Each row must
match the complete declared width, including unrecognized properties.
Strings may be quoted. Integers, finite reals (including D exponents) and
logical T/F, true/false or 1/0 values are checked and retained with their
declared types. Every frame requires `species:S:1` and `pos:R:3`.

Native state columns are `vel:R:3` or `momenta:R:3`, `mass:R:1`,
`charge:R:1`, `id:I:1` and `type:I:1`. Momenta divide by the final supplied
mass. Simultaneous velocity and momentum columns are rejected. Missing
velocities and charges become zero. IDs default to sequential row numbers;
explicit IDs must be distinct and positive and sort the state and retained
properties together. Types default to sorted element symbols; written `type`
values or explicit `type_by_element` rows can supply them instead. Explicit
element type rows take precedence and must cover all selected elements.

`Lattice` accepts nine Cartesian values, a nested three-by-three array with
cell vectors as rows, or three diagonal lengths. Its default periodic mask is
true in all directions. Without a lattice the default is an open system.
`pbc` supplies three logical values. A periodic direction requires a lattice
or a Python-supplied `Cell`. General right-handed vectors are rotated into
the native restricted axes along with positions and velocities. No origin
shift, image reconstruction, orientation, chemical bond or force-field
inference is performed. A Python `cell=` overrides file geometry and
boundaries while retaining the file-to-native basis rotation. Top-level
run-file cell fields can override imported fields as usual.

`ExtendedXYZData` extends `CoordinateData` with immutable `attributes`
(header strings with enclosing quotes removed), `property_schema`, and
`properties` (typed, ID-sorted per-atom data in the original file basis).
It also exposes `source_to_native`. Written forces, energies, stress and
other properties remain reference data; simulations evaluate explicitly
selected native potentials. `Timestep` becomes the imported State step and
`Time` remains metadata; run files start their own simulation clock.

Plain `read_xyz` retains its strict four-column behavior and uninterpreted
comment. This separate reader deliberately requires `Properties` and chemical
`species`, rather than applying the specification's plain-XYZ fallback or
atomic-number alternatives. Other velocity/charge spelling conventions are
retained as extra columns and do not silently assign physical state.

## Validation and references

[Archived source benchmark](../benchmarks/results/extxyz-import/README.md)
contains 32 controls, 96 imported frames and 32 exact continuations. All
eight combinations of optional LAMMPS velocity/force/mass columns are covered
for orthogonal, triclinic, partially periodic and open cells. The parser
agrees exactly with independently rounded full-precision custom dump values.
The maximum source-output position/velocity rounding is 4.57e-6/5.00e-7;
parsed-state force differences reach 7.37e-6. At full source precision,
Morse energy/force differences are 2.23e-16/1.12e-16. An independent direct
Morse sum on parsed coordinates differs by at most 5.56e-17.

The pinned source rejects optional-column custom line formats because
`DumpXYZ::init_style` checks for exactly one string and three reals before
the extended writer's formatter is installed. The unchanged reference
therefore uses default six-significant-digit atom output. These differences
are recorded separately from reader agreement. Its lattice header also uses
six significant digits; benchmark cells use exact short decimal entries.
Tests additionally cover reordered columns, immutable typed metadata,
general cells, momenta, missing/overridden masses, malformed/truncated frames
and protocol continuation after deleting the original coordinate file.

References: [libAtoms extended XYZ specification](https://github.com/libAtoms/extxyz),
[LAMMPS dump extxyz manual](https://docs.lammps.org/dump.html),
source `src/EXTRA-DUMP/dump_extxyz.cpp` and `src/dump_xyz.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).

[Extended XYZ export](extxyz-export.md) supplies the matching streaming writer
and CLI output. Its explicit native state header enables body geometry,
spin and charge-velocity reconstruction; unmarked files retain the
reference-property behavior described above.
