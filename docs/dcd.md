# DCD coordinate trajectories

`read_dcd`, `iter_dcd`, `read_dcd_header`, `DCDWriter`, and `write_dcd` use
the standard library. They support the CHARMM coordinate DCD profile
written by LAMMPS, with either byte order, 32-bit record markers, float32
coordinate axes and optional float64 unit-cell records.
[Fixed-atom records](dcd-fixed.md) retain first-frame coordinates and export
selected fixed IDs. Additional dimensions, XPlor headers and 64-bit record
markers fail explicitly.

```python
from matterweave import read_dcd, iter_dcd, write_dcd

snapshot = read_dcd('trajectory.dcd', frame=4, masses=12.011,
                    periodic=(True, True, False))
for snapshot in iter_dcd('trajectory.dcd', mass_by_type=((1, 12.011),)):
    print(snapshot.state.step, snapshot.state.positions)

# frames may contain Python States or NumPy Frames, at one fixed step interval.
write_dcd('output.dcd', frames, dt=0.002, interval=10)
```

DCD records positions and cell geometry. It omits IDs, masses, types,
charges, velocities, connectivity, origin, periodic flags and body orientation.
Supply positive `masses` (one number or a particle array), or `mass_by_type`
with optional `types`. `ids` default to zero-based file order, `types` to
one and `charges` to zero. Explicit arrays follow file order. Velocities
are always zero on import. DCD coordinates have float32 precision;
[checkpoints](run-files.md#trajectory-output-and-restart) retain simulation state
for exact continuation.

Alternatively pass `template=point_state` or `template=imported_lammps_data`.
Template particles are ordered by sorted original IDs, matching the source
DCD writer. A data template retains topology, coefficients, molecule IDs and
type labels. Its velocities are discarded. The particle count must match;
group membership is not inferred. Templates cannot also specify explicit
particle metadata. Finite-particle templates fail because DCD omits their
orientation/spin; positions alone can still be exported from finite particles.

Cells store `[a, cos(gamma), b, cos(beta), cos(alpha), c]`. The reader also
accepts angle triplets in degrees when they lie outside the cosine range.
Reconstruction produces the native restricted triclinic cell. Periodic flags
default to the template/fallback cell, or all three axes for a recorded cell.
Override them explicitly with three booleans. A trajectory without recorded
cells uses the optional `cell=Cell(...)` fallback or the template cell;
otherwise its coordinates are open. Periodic axes require cell geometry.

`origin` defaults to a data template's origin, otherwise zero, and is
subtracted from recorded Cartesian coordinates after float32 decoding.
Supply the source origin for nonzero lower bounds. Wrapped input stays
wrapped: DCD contains no image flags from which to recover winding numbers.
Unwrapped source output preserves translations subject to float32 precision.
Units are unchanged. Header `dt` is retained without converting CHARMM time
units or applying it to a new run; the pinned LAMMPS writer stores its timestep
directly. A zero header timestep denotes unknown physical time.

`read_dcd_header` exposes frame count, particle count, first/last step,
interval, timestep, byte order, titles and cell presence. The reader checks
record lengths and markers, finite coordinates, positive-volume cells,
header cadence and supported flags. `max_atoms=1000000` bounds allocations;
raise it explicitly for larger systems. Exhausting `iter_dcd` additionally
rejects trailing bytes. Selecting one frame does not inspect later frames.

## Run files and command line

The runnable [example](../examples/dcd-import.json) imports a selected frame
with explicit masses and periodic flags:

```json
"system": {
  "format": "dcd", "file": "trajectory.dcd", "frame": 4,
  "types": [1, 2], "mass_by_type": [[1, 12.011], [2, 1.008]],
  "periodic": [true, true, false]
}
```

Use `"template_file":"molecule.data"` instead of explicit particle arrays
to retain LAMMPS point-particle metadata and select imported topology or
coefficients with the existing `"topology":"system"` and coefficient options.
Both paths are relative to the JSON file. `frame`, `periodic`, `origin`, and
`max_atoms` remain available with a template. Top-level run arrays can override
the resulting starting state. A new run starts at step zero and uses its own
explicit `dt`. Imported coordinates and templates are embedded in protocols
and checkpoints, so continuation does not require those input files.

```sh
matterweave --input examples/dcd-import.json --backend numpy \
  --dump trajectory.dcd --dump-format dcd --dump-every 10 \
  --checkpoint state.npz > energy.csv
```

Output files are created exclusively. DCD output sorts IDs, writes unwrapped
coordinates, updates header counts after every complete frame, and samples
at a fixed interval relative to the first emitted step. It omits a final
off-interval frame. Resumed output retains that same rule relative to its new
first step. Protocol boundaries can emit the same step more than once;
DCD retains the first coordinate snapshot at that step. Protocol output
uses header `dt=0` because physical timesteps may change between stages.

The Python writer also offers `unwrap=False`, `endian="big"`, and an ASCII
`title` of at most 80 characters. Wrapping uses the complete tilted lattice
and only periodic axes, around origin zero. Particle IDs, cell presence and
step cadence must remain constant. Cell lengths/angles may vary. A positive
writer timestep rejects NumPy frames whose timestep changes; use `dt=0`
for unknown physical time. Empty output, changing IDs/cadence, nonfinite or
unrepresentable float32 coordinates fail. A rejected frame preserves the
previously completed trajectory prefix.

## Validation and source conventions

The [reproducible benchmark](../benchmarks/dcd.py) and
[archived results](../benchmarks/results/dcd/README.md) compare 42 unchanged
source controls and 270 frames. Source/native coordinate records are byte
identical, independent record decoding agrees, and six ballistic trajectories
match analytic float32 positions. Orthogonal, triclinic, partial-periodic and
shifted-origin cells, two output frequencies, NVE/NVT/NPT, and 42 exact native
checkpoint continuations are covered. Tests add independent big/little-endian
and degree-angle fixtures, malformed files, template metadata, CLI cadence,
staged timestep changes, and source-independent continuation.

The consulted [dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[unwrap manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
and [DCD writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-DUMP/dump_dcd.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
LAMMPS defaults to wrapped DCD positions; native output defaults to unwrapped
positions. Native titles omit timestamps for reproducibility. Cell angle
roundoff may differ by one last bit; coordinate records agree exactly.
