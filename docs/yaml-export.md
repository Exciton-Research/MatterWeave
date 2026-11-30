# YAML trajectory export

YAMLWriter and write_yaml write one YAML 1.2 document per native snapshot,
using the source LAMMPS keywords/data trajectory schema. The implementation
uses a JSON flow mapping inside YAML document markers, preserving numeric
precision without an additional YAML dependency.

```python
from matterweave import YAMLWriter

with YAMLWriter('trajectory.yaml', units='lj') as out:
    for frame in frames:
        out.write(frame, potential_energy=frame.potential_energy,
                  pressure=frame.pressure_tensor)
```

Each document starts with --- and ends with .... It contains creator
MatterWeave, timestep, natoms, six boundary flags, box, keywords and data.
Orthogonal boxes have three lower/upper bound rows. Tilted boxes use bounding
limits followed by xy,xz,yz, matching the source dump convention. The cell
comes from State.cell or the current array-frame cell/box; an explicit box
can be supplied to write. A cell is required. Open directions use f,f and
periodic directions p,p.

Owner columns begin with id,type,mass,xu,yu,zu,vx,vy,vz,q. Coordinates remain
unwrapped. Available forces add fx,fy,fz. Spheres add radius and spin;
ellipsoids add full shape lengths, quaternion and angular momentum.
Available torques and charge velocities also have named columns. There is
no inferred chemical label, unit conversion or force-field assignment.
IDs default to one-based row numbers; preserve_ids=True keeps positive
64-bit State IDs. Integer IDs/types are serialized as integers. Floating
values retain round-trip precision, including scientific notation with a
decimal mantissa. Owner rows retain their snapshot order.

Optional units is an explicit ASCII token, and time is an explicit finite
observation. Neither is inferred from the step number. Passing
potential_energy and/or six-component pressure generates a source-style
thermo block: a keywords mapping and a corresponding data mapping. Generated
energy observations include Step, PotEng, KinEng and TotEng; pressure uses
Pxx,Pyy,Pzz,Pxy,Pxz,Pyz. KinEng uses the native center kinetic energy.
Alternatively, thermo accepts an explicit bounded numeric name/value mapping,
with JSON quoting protecting names that contain YAML punctuation. Explicit
and generated thermo observations cannot be combined.

Every document is validated before writing. Existing files are never
overwritten. Earlier completed documents remain available if a later frame
fails. Empty exports and writes after close are rejected. max_atoms,
max_values and max_bytes bound owners, owner values and complete document
size; defaults are one million, ten million and 128 MiB. This visualization
and analysis format does not replace a complete physical checkpoint.

## CLI and examples

```sh
python3 -m matterweave --input examples/yaml_point.json --backend numpy \
  --dump trajectory.yaml --dump-format yaml --dump-every 4 \
  --pressure --checkpoint phase.npz
```

The CLI writes reduced-unit lj metadata and energy/pressure observations.
It includes initial, interval and terminal snapshots, retaining duplicate
protocol boundary steps as separate documents. It omits physical time
because protocol timesteps can vary. The library can attach explicit time
when the caller knows it. Source arbitrary compute/fix/string columns and
filename wildcard expansion are outside this writer; native numeric physical
fields and explicit thermo observations are supported.

See the [point input](../examples/yaml_point.json),
[body input](../examples/yaml_body.json) and
[runner](../examples/yaml_export.py). Scalar/NumPy runs and input-independent
checkpoint continuation use the same native format.

## Source conventions and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[dump_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
[dump_yaml.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-DUMP/dump_yaml.cpp),
[dump.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump.cpp), and
[dump_custom.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp). Native uses creator MatterWeave
and JSON flow syntax rather than source block/flow formatting. Parsed field
names, values, boundary flags, box layout and thermo layout follow the source
schema. YAML 1.2 tools can parse both layouts as document streams.

The [benchmark](../benchmarks/yaml_export.py) and
[archived controls](../benchmarks/results/yaml-export/README.md) compare
416 source trajectory frames across orthogonal/tilted cells, open/periodic
directions, free/interacting motion and optional thermo/time/unit metadata.
Independent 100-digit ballistic checks cover free motion. Native point,
sphere and ellipsoid NVE/NVT/NPT controls verify physical fields and changing
cells. Deleted-input protocols retain duplicate boundaries and complete
physical continuation. All 49 benchmark checkpoint continuations are exact.

[YAML trajectory import](yaml-import.md) provides read_yaml/iter_yaml and
system format yaml, with frame selection, explicit missing masses and
resolved physical inputs for complete native checkpoint continuation.
