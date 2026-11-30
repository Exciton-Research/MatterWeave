# Starting from a custom dump snapshot

`read_lammps_dump(path, frame=0, mass_by_type=())` reads one zero-based
frame. `iter_lammps_dump(path, mass_by_type=())` streams all frames.
Both return `LammpsData` objects with an immutable State and source origin.
Positive IDs are sorted; the Python State retains the dump timestep.

```python
from matterweave import read_lammps_dump
state = read_lammps_dump('trajectory.dump', frame=10,
                         mass_by_type=((1,1.),(2,2.))).state
```

Run files use `"system":{"format":"lammps_dump","file":"trajectory.dump",
"frame":10,"mass_by_type":[[1,1],[2,2]]}`. Explicit run-file arrays can
override imported values. A new run starts its own step clock. Dump input
supplies a starting configuration; thermostat/random/contact histories
require a checkpoint for exact continuation.

Supported files are uncompressed text `dump custom` with orthogonal or
restricted triclinic bounds and boundary flags. Bounding extents are
converted to lattice lengths/tilts; the origin is subtracted from Cartesian
positions and retained separately. Fixed/shrink-wrap/minimum boundaries
become open directions for this snapshot, without ongoing shrink wrapping.
[General `abc origin` cells](general-dump.md) are rotated to the canonical
restricted frame, including velocities and spin vectors. Quaternion
columns retain the source restricted-frame convention by default;
`orientation_frame="general"` selects explicitly general-frame quaternions.

Position triplets are selected in order `xu/yu/zu`, `xsu/ysu/zsu`,
`x/y/z`, `xs/ys/zs`. Scaled positions use the complete lattice matrix.
Wrapped triplets add `ix/iy/iz` translations when present; unwrapped
triplets ignore image flags. Nonzero image shifts along open directions fail.
Without image flags wrapped positions retain the coordinates written.

`id` is required. `type` defaults to one; `q` and omitted velocities
default to zero. Supply per-atom `mass` or `mass_by_type`; mapping values
override file masses. Units are unchanged. Duplicate IDs/columns, truncated
frames, nonfinite properties and partial vector columns fail. Extra force
or compute columns are ignored. `mol` labels are retained; topology and
coefficients are not inferred.

Native finite-particle columns are supported: `radius` or `diameter` with
optional `omegax/omegay/omegaz`, or full diameters `shapex/shapey/shapez`
with `quatw/quati/quatj/quatk` and optional `angmomx/angmomy/angmomz`.
Missing angular motion defaults to zero. Other column aliases must be
renamed explicitly.
Zero-shape point rows may accompany finite ellipsoids. An all-zero point
quaternion is replaced by an identity placeholder and contributes no
rotation; [mixed point/body conventions](mixed-aspheres.md).

The [benchmark](../benchmarks/dump_import.py) imports unchanged source
`write_dump` output in all four coordinate conventions, with shifted
origins, remote images, tilted/partial/open cells and known masses/charges/
velocities. Input geometry is the independent reference. Tests also cover
streaming, finite-particle round trips, malformed input and file-independent
protocol continuation. [Results](../benchmarks/results/dump-import/README.md).

The consulted [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst)
and [`dump_custom.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp)
are from revision `06428256f980b63d014d81b9ad973a6141976a1b`.
