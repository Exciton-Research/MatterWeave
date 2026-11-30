# AtomEye CFG snapshot export

CFGWriter and write_cfg export native State/Frame snapshots as extended CFG,
with one configuration per new ASCII file. Cell vectors, per-owner mass,
explicit type labels and scaled coordinates use 17 significant digits.

```python
from matterweave import CFGWriter

with CFGWriter('snapshot.*.cfg', type_elements={1:'H',2:'C'},
               auxiliary=('id','type','vx','vy','vz','q','fx','fy','fz')) as out:
    for frame in frames:
        out.write(frame)
```

A single wildcard in the filename expands to the zero-based output ordinal.
This preserves both snapshots at duplicate protocol boundary steps. It
intentionally differs from source dump cfg's timestep wildcard. Directory
wildcards and multiple wildcards are rejected. A literal filename accepts
one snapshot. Existing files are never overwritten. Every snapshot is
validated before its file is created; earlier completed files remain
available if a later snapshot fails. Empty exports and writes after close
are rejected. write_cfg(pattern, frames, **options) consumes an iterable.

A cell is required, using State.cell or the array frame's current settings.
An explicit box can supply an orthogonal cell through writer.write. Fractional
coordinates follow the restricted triclinic row vectors H0. The default
wraps periodic fractional directions into [0,1); open directions retain their
coordinates. CFG does not record native periodicity or image flags.

unwrap=True matches the source xsu/ysu/zsu display convention:

    A = 10
    s_CFG = (s_native - 0.5)/10 + 0.5

H0 remains the native cell matrix. AtomEye therefore shows an expanded cell,
with relative physical separations preserved. To recover native fractional
coordinates, use s_native=10*s_CFG-4.5. This display expansion does not clip
coordinates or wrap them into the expanded cell. It is not the physical
simulation box. The usual A=1 mode needs no such conversion.

The header's Angstrom label follows source CFG text. Native lengths and
masses are written in their existing units; no conversion is inferred from
this label. Explicit type_elements maps every exported type to an element
name. Without a mapping, the source-compatible C rendering placeholder is
used for all types; this does not assign chemical identity or masses.
Rows retain the snapshot order. IDs default to one-based row numbers;
preserve_ids=True retains positive 64-bit State IDs. CFG lacks dedicated
native ID/type fields, so auxiliary columns preserve them when requested.

## Optional owner fields

auxiliary defaults to id,type,vx,vy,vz,q. These appear after the three scaled
coordinates, with .NO_VELOCITY. in the header; velocity components are named
auxiliary properties, matching source extended CFG. Additional supported
names are mass, fx/fy/fz, radius, omegax/omegay/omegaz, shapex/shapey/shapez,
quatw/quati/quatj/quatk, angmomx/angmomy/angmomz, tqx/tqy/tqz and qvelocity.
Shape columns contain full axis lengths, twice native semiaxes. Unknown,
repeated, missing or nonfinite requested properties fail explicitly. Forces
may be supplied to writer.write for State snapshots; array frames already
carry them. Arbitrary compute/fix/expression columns are outside this writer.

max_atoms, max_values and max_bytes bound owners, coordinate/auxiliary values
and complete ASCII payload size. Defaults are one million, ten million and
128 MiB. Native force fields and restart data are unaffected by this export.
CFG is a visualization interchange, not a complete physics checkpoint.

## CLI and verification

```sh
python3 -m matterweave --input examples/cfg_point.json --backend numpy \
  --dump 'snapshot.*.cfg' --dump-format cfg --dump-elements H C \
  --dump-every 4 --checkpoint phase.npz
```

Quote the wildcard for the shell. The CLI requires exactly one filename
wildcard and uses default auxiliary columns. It retains the initial,
interval and terminal snapshots, including an off-interval final step.
Resuming a physical checkpoint can write a new CFG sequence with no original
run or coordinate files. The [example runner](../examples/cfg_export.py)
and [body input](../examples/cfg_body.json) show the Python and finite-body
flows.

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[dump_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
[dump_cfg.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_cfg.cpp), and
[dump_custom.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp). Native preserves more printed
precision than source CFG's fixed-six-decimal mass and default cell header.
The source tenfold unwrapped display expansion is retained. Native ordinal
filenames preserve duplicate native protocol steps; source uses step numbers.

The [benchmark](../benchmarks/cfg_export.py) and
[archived results](../benchmarks/results/cfg-export/README.md) compare source
point trajectories in orthogonal/tilted cells, wrapped/unwrapped modes,
explicit/default labels and optional auxiliaries. An independent 100-digit
triangular-cell calculation checks scaled coordinates, including partly
periodic cells. Native point, sphere and ellipsoid NVE/NVT/NPT snapshots
check dynamic cells and owner fields. Deleted-input protocols preserve both
boundary frames and complete physical checkpoint continuation. CLI checks
exercise scalar/NumPy output, wheel agreement, interval/final snapshots and
input-independent physical restart.

[Extended CFG import](cfg-import.md) accepts read_cfg or system format cfg
with explicit periodicity and optional source-unwrapped display recovery.
Physical fields are resolved before saving protocols and checkpoints.
