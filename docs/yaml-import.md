# Source-schema YAML trajectory import

read_yaml and iter_yaml import source LAMMPS YAML trajectories and native
[JSON-flow YAML output](yaml-export.md), with no additional YAML dependency.
Run files accept system format yaml and zero-based frame selection.

```python
from matterweave import read_yaml, iter_yaml

system = read_yaml('trajectory.yaml', frame=4)
for snapshot in iter_yaml('trajectory.yaml'):
    print(snapshot.state.step, snapshot.state.cell)
```

```json
"system":{"file":"trajectory.yaml", "format":"yaml", "frame":4,
          "mass_by_type":[[1,1.008],[2,12.011]]}
```

The supported grammar is the source timestep/natoms/boundary/box/keywords/data
schema, with optional creator, units, time and thermo. Each document needs
explicit --- and ... markers. Source block sections with flat flow lists and
native JSON flow mappings are supported. Arbitrary YAML tags, anchors,
aliases, nested application mappings, compression and filename expansion
are outside this reader. Duplicate mapping keys, unknown top-level keys,
truncated documents, inconsistent row widths/counts and nonfinite physical
values fail explicitly. Comments between source records are accepted.

## Physical fields and cell conventions

The six source boundary flags determine periodic directions. Three bound
pairs describe an orthogonal box; a fourth row supplies xy,xz,yz for a
restricted triclinic cell. Bounding limits are converted to true cell
vectors, the original origin is retained as metadata, and positions have
that origin subtracted. Positive 64-bit IDs are sorted, with every reference
column reordered identically. Integer IDs retain exact values above 2^53.

Physical conversion uses the existing native custom-dump reader. Complete
xu/yu/zu or xsu/ysu/zsu takes precedence over wrapped x/y/z or xs/ys/zs.
Complete ix/iy/iz unwraps wrapped coordinates; image flags along open
directions must be zero. Complete velocity components restore center
velocities, otherwise zero. Mass comes from per-owner mass columns or
explicit mass_by_type, whose values override file masses. There is no
chemical mass, force field, bond or unit conversion inference.

q restores charges. Radius/diameter and complete optional spin columns
restore spheres; full shape lengths plus quaternions restore ellipsoids,
with optional angular momentum. Partial physical vector groups or
incompatible finite geometries are rejected. Native qvelocity restores
charge velocities, requiring the corresponding charge-dynamics model when
used in a run file. Source compute/fix columns must use recognized physical
names to populate State; unknown names remain reference properties.

YAMLData extends LammpsData with immutable attributes, properties and thermo.
Attributes retain creator, units and time when present. Properties retain
all declared numeric/string owner columns in sorted ID order. Thermo maps
its declared names to finite numeric values. Stored forces, torques,
energies and other observations remain reference data; the selected
simulation potential evaluates new forces and energy. No stored observation
is installed as an integration cache.

State.step retains the snapshot's printed timestep. A new run-file simulation
uses the normal run-file clock and resolved physical fields; hidden
thermostat, barostat, random or contact-history state is not inferred from
these snapshots. Save a complete native checkpoint after initialization for
exact physical continuation. Protocols/checkpoints embed resolved inputs,
so the YAML and run-file sources can be removed before continuing.

max_atoms, max_values, max_columns and max_bytes bound owners, owner values,
column/thermo widths and each complete document. Defaults are one million,
ten million, 1024 and 128 MiB. iter_yaml reads one document at a time;
read_yaml closes the stream immediately after its selected document.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst),
[dump_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump_modify.rst),
[dump_yaml.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-DUMP/dump_yaml.cpp),
[dump.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump.cpp), and
[dump_custom.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp). This reader implements source
output conventions; it does not claim source read_dump itself accepts YAML.

The [benchmark](../benchmarks/yaml_import.py) recreates matched source/native
trajectories through the completed exporters and imports every snapshot.
Independent 100-digit cell calculations check geometry; all serialized
properties and thermo observations are checked. Point/sphere/body inputs,
nonzero stored reference forces, selected later frames, deleted inputs and
protocol boundary continuations exercise resolved physical state.
[Archived controls](../benchmarks/results/yaml-import/README.md) record the
actual source errors, imported-frame counts and exact continuation counts.
