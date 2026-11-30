# General triclinic custom dumps

`read_lammps_dump` and `iter_lammps_dump` read `ITEM: BOX BOUNDS abc origin`
with three boundary flags and four values per row. The first three values
are the A, B and C edge vectors; each row's fourth value supplies one
Cartesian origin component. Vectors must be finite, independent and
right-handed. Singular or left-handed cells are rejected.

The reader chooses a proper Cartesian rotation `R` placing A along native
positive x, B in native xy with positive y, and C at positive z. The result
is the ordinary restricted `Cell`, without lattice reduction or unit
conversion. For Cartesian coordinates,

```text
x_native = R*(x_written-origin)
v_native = R*v_written
L_native = R*L_written
omega_native = R*omega_written
```

Scaled positions use the complete canonical lattice directly. Wrapped
positions additionally use their integer image flags; unwrapped positions
ignore those flags. Periodic/open boundary labels retain their lattice
direction meaning after rotation. `LammpsData.origin` retains the written
origin; `source_to_native` exposes `R`. Orthogonal/restricted imports expose
the identity rotation. Canonical state fields are embedded in run files,
protocols and checkpoints, so continuation needs no original dump.

Quaternion columns need an explicit convention. In source LAMMPS,
`triclinic/general yes` rotates native Cartesian/vector attributes, including
velocity, angular velocity and angular momentum. Quaternion columns usually
come from `compute property/atom` and are renamed to `quatw/quati/quatj/quatk`.
These computed values remain in the internal restricted frame. Therefore
`orientation_frame="restricted"` is the default and retains those values.
This is important when reconstructing an anisotropic particle together with
its rotated angular momentum.

If a writer supplies quaternions relative to the written general Cartesian
axes, use `orientation_frame="general"`. The reader applies the rotation
quaternion on the left before normalizing body-to-space orientation.
This field is accepted by both Python readers and a run-file `system`
object. Positive semiaxes remain body-axis lengths and are not rotated.
An all-zero quaternion on a zero-shape point becomes an identity placeholder.
Native vector-column names must describe vectors in the written Cartesian
frame; renamed computed vectors retain whatever frame their writer supplied.

```json
{"system":{"format":"lammps_dump","file":"general.dump",
           "orientation_frame":"restricted"}}
```

This is a `system` fragment; supply the desired potentials and run settings.
[Complete source-dump example](../examples/general-dump.json).
Native force evaluation, integration and output use the canonical restricted
frame. Rotated force/dipole/torque columns outside the reader's supported
state fields are ignored, as with other custom dumps.
[General triclinic data files](general-data.md) are also supported, with
their source data-file quaternion convention.

The [benchmark](../benchmarks/general_dump.py) reads 16 unchanged source
general dumps: two nontrivial rotations, point/ellipsoid systems and all
four Cartesian/scaled/wrapped/unwrapped conventions. Analytically rotated
input states independently specify positions, vectors, cell, orientation
and origin. Native functions evaluated on expected and parsed states agree
to rounding error. All 16 continuations are exact.
[Measurements and reproduction](../benchmarks/results/general-dump/README.md).
Unit tests also cover sphere spin, mixed point storage, half-turn rotations,
open directions, explicit general-frame quaternions, invalid cells and
input-independent protocols. The readers retain a standard-library runtime.

References consulted: local `doc/src/dump.rst`, `dump_modify.rst`,
`read_data.rst`, `src/dump_custom.cpp`, `domain.cpp`, `math_extra.cpp`
and `compute_property_atom.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Source scaled-unwrapped output
loses low fractional bits through its image-offset arithmetic; the benchmark
retains an explicit roundoff bound for that representation.
