# Import an existing LAMMPS system

MatterWeave can read LAMMPS data files directly with its native parser.
Supported point-particle styles are `atomic`, `charge`, `molecular`, `full`,
`bond` and `angle`. Import includes masses, particle types and charges,
velocities, molecule IDs, unwrapped positions, orthorhombic/restricted
triclinic cells, image flags, and typed bonds/angles/dihedrals/impropers.
Choose native force models explicitly; reading coordinates does not establish
that an entire force field is supported.

## Run-file interface

```json
{
  "version": 1,
  "system": {"file": "fluid.data", "format": "lammps_data",
             "atom_style": "atomic"},
  "potentials": [
    {"style": "lennard_jones_mixture", "lammps_coefficients": "lj/cut",
     "cutoff": 2.5, "mix": "geometric"}
  ],
  "dt": 0.002,
  "steps": 100
}
```

Save this beside a matching reduced-unit data file and run
`matterweave --input run.json --backend numpy --checkpoint run.npz`.
The `system.file` path is relative to the JSON file. `format` defaults to
`lammps_data`. If the data has an `Atoms # style` comment, `atom_style` can
be omitted; otherwise it is required. Conflicting style declarations fail.

All lattice directions default to periodic because data files do not specify
boundary conditions. Supply `"periodic": [true,false,true]` inside `system`
for a partially periodic cell. Masses come from `Masses`; optional
`"mass_by_type": [[1,12.011],[2,1.008]]` overrides or supplies them. Absent
velocities default to zero. Explicit top-level state fields override imported
fields and must match the imported row count/topology.

Imported atoms are sorted by their original ID. Run files renumber that order
to zero-based particle rows; the Python reader retains original IDs. The
source lower bounds are subtracted to give origin zero. Image flags add the
corresponding full lattice vectors, so positions remain unwrapped. Imported
files are expanded before protocol persistence. Restart does not require
retaining the source file.

## Molecular topology and coefficient conversion

For molecular data, select the source topology and coefficient conventions:

```json
"potentials": [
  {"style": "typed_bonds", "topology": "system",
   "lammps_coefficients": "harmonic"},
  {"style": "typed_angles", "topology": "system",
   "lammps_coefficients": "harmonic"},
  {"style": "typed_dihedrals", "topology": "system",
   "lammps_coefficients": "opls"},
  {"style": "pppm", "cutoff": 3.5, "alpha": 0.65,
   "mesh": [48,48,48], "order": 6}
],
"special_bonds": {"lj": [0,0,0.5], "coul": [0,0,0.5], "bonds": "system"}
```

`lammps_coefficients` selects how to interpret the file's coefficient section;
no force style is inferred from the section name. Harmonic bond/angle
coefficients are doubled for the native one-half convention; equilibrium
angles and dihedral phases convert from degrees to radians. Typed dihedrals
accept source `opls`, `harmonic`, or `fourier` conventions. LJ mixture import
accepts `lj/cut` diagonal `Pair Coeffs` or explicit `PairIJ Coeffs`, with a
per-row or supplied cutoff. Mixing and cutoff-shift conventions must also
match the intended force field.

CHARMM import additionally supports energy-switched LJ with distinct 1-4
parameters, Urey-Bradley angles, weighted dihedrals and harmonic impropers.
[Model names, coefficient conventions and peptide example](charmm.md)

Class II import reads the main and all eight bonded cross-coefficient
sections with `lammps_coefficients:"class2"`. Select `class2_bonds`,
`class2_angles`, `class2_dihedrals` or `class2_impropers`; their energy
coefficients retain LAMMPS factors and their imported angles become radians.
The `class2_lj` pair style imports `"lj/class2"` coefficients with
sixth-power epsilon/sigma mixing.
[Complete example and supported scope](class2.md)

`atom_style ellipsoid` additionally reads finite-size shapes, orientations,
space angular momenta and density-derived masses. The native `gayberne`
style imports per-type relative well depths and pair coefficients using
`lammps_coefficients:"gayberne"`.
[Ellipsoid conventions and runnable NVT example](ellipsoids.md)

Use `"topology": {"types": [1,3]}` to select interactions by their topology
type. Explicit native `coefficients` can replace source coefficient import.
For a uniform bonded model such as FENE, use its native parameters together
with `"topology":"system"`; the source topology type is dropped explicitly.
The source bonds can supply nonbonded exclusions even without spring forces.

General triclinic vector headers, finite-size/rotational atom styles, type
label maps, unsupported extra sections and malformed counts/IDs are rejected.
Nonzero image flags along nonperiodic directions are rejected; LAMMPS resets
those flags to zero instead. Constraints are configured separately, because
data-file topology does not specify which bonds/angles should be constrained.
The importer does not execute LAMMPS scripts or assign unsupported force fields.

## Python interface

```python
from matterweave import TypedBonds, evaluate, read_lammps_data

data = read_lammps_data("molecule.data", atom_style="full")
bonds = TypedBonds(data.topology["Bonds"],
                   data.typed_coefficients("Bonds", "harmonic"))
result = evaluate(data.state, [bonds], virial=True)
print(len(data.state.ids), result.energy)
```

`data.topology` contains original atom IDs followed by an interaction type.
`data.rows("Bonds")` converts these to dense row indices for the NumPy API.
The reader also exposes `molecule_ids`, `origin`, `atom_style`, raw coefficient
rows, and `run_fields()` for constructing a self-contained run specification.
The bundled 2004-atom peptide can use the native [CHARMM molecular terms](charmm.md).
Select those conventions explicitly; importing topology does not choose a force field.

## Units

LAMMPS data files do not declare a unit system. The native engine uses
consistent length, mass and energy with Coulomb conversion constant one.
It does not automatically convert real/metal time, charge or temperature.
For comparison with LAMMPS, the following conversions use its constants from
`src/update.cpp`:

| Input convention | Native conversion |
| --- | --- |
| `real`: length Angstrom, energy kcal/mol, mass amu | Coordinates, masses, energies and conservative forces retain their numeric values. |
| `real` charges in electron units | Multiply by `sqrt(332.06371)`. |
| `real` timestep in fs / velocity in Angstrom/fs | Divide timestep by `48.88821291`; multiply velocity by `48.88821291`. |
| `real` temperature in K / pressure in atm | Multiply temperature by `0.0019872067`; divide pressure by `68568.415`. |
| `metal`: length Angstrom, energy eV, mass amu | Coordinates, masses, energies and conservative forces retain their numeric values. |
| `metal` charges in electron units | Multiply by `sqrt(14.399645)`. |
| `metal` timestep in ps / velocity in Angstrom/ps | Divide timestep by `sqrt(1.0364269e-4)`; multiply velocity by that same square root. |
| `metal` temperature in K / pressure in bar | Multiply temperature by `8.617343e-5`; divide pressure by `1.6021765e6`. |

Output uses native units as well. Apply inverse conversions when presenting
temperature, pressure, velocity and elapsed time in physical units.
[The water benchmark](../benchmarks/imported_water.py) performs these
conversions explicitly and compares an unchanged 4500-atom source file.

To build and run a complete native rigid-water case from that snapshot:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.rigid_water \
  --data /path/to/lammps/examples/rdf-adf/data.spce --out rigid-water --steps 50
```

This writes `rigid-water/rigid-water.json`, a self-contained 1500-molecule
SPC/E run with PPPM, 4500 RATTLE distances and a 300 K Nose-Hoover target.
The helper initializes tangent velocities and converts the physical units
explicitly. It measures constraint errors and checks exact continuation from
an intermediate checkpoint. Use the generated file with the regular CLI:

```sh
matterweave --input rigid-water/rigid-water.json --steps 1000 \
  --temperature --pressure --checkpoint production.npz > production.csv
```

CSV temperature is in native energy units; divide it by `0.0019872067` for
kelvin. This short validation does not establish equilibrated water properties.

The reader was checked against the
[`read_data` manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/read_data.rst),
`src/read_data.cpp`, `src/atom_vec_charge.cpp`,
`src/MOLECULE/atom_vec_full.cpp` and `src/update.cpp`, at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
