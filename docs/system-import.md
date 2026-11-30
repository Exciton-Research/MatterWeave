# Import an existing LAMMPS system

[N-M coefficients](nm-pairs.md) load nm/cut and nm/cut/split rows into
explicit radial mixtures, including optional per-pair cutoffs.

[Embedded-ion files](eim.md) retain element masses/electronegativities and
pair functions separately from coordinates and explicit State masses.

[EDIP potential files](edip.md) supply directed pair, coordination and
angular coefficients independently of the imported coordinate format.

[Vashishta potential files](vashishta.md) supply fitted element-triplet
parameters separately from coordinates, with explicit charge conversion.

[Live-diameter LJ imports](sphere-lj.md) read epsilon and cutoff-ratio
rows from sphere data while preserving actual per-particle radii.

[Bond-valence coefficient imports](bond-valence.md) read scalar/vector
PairIJ parameters and optional pair cutoffs, with explicit unlike rows.

[E3B water selection](e3b.md) uses explicit native water IDs or numeric
oxygen-type inference after coordinates are loaded. E3B parameters are
explicit or preset values; they do not come from Pair Coeffs sections.

[Coulomb correction settings](coulomb-exclusions.md) use explicit
molecular topology and charge weights with a separately configured full solver.

[GROMACS coefficient imports](gromacs.md) read standalone/combined
source LJ rows, preserving source cutoffs and mixing; add the charge term separately.

[RelRes coefficient imports](relres.md) read `lj/relres` fine/coarse
parameters and four cutoffs with source site-class mixing.

[Slater Ewald settings](slater-ewald.md) use global decay length/cutoff
and explicit reciprocal settings; the uniform model has no per-type coefficients.

[Slater cutoff imports](slater-coulomb.md) read `coul/slater/cut` rows
with explicit decay length, dielectric and geometric/arithmetic/sixth-power mixing.

[MOMB coefficient imports](momb.md) read typed Morse/dispersion rows
with optional cutoffs and explicit global scale/damping conventions.

[MDF coefficient imports](mdf-pairs.md) read `lj/mdf`, `lennard/mdf` and
`buck/mdf` rows with inner/outer cutoffs and source LJ mixing.

[Born/Gaussian, Pedone and fluid imports](fluid-radial.md) read source
`born/gauss`, `pedone`, `ufm` and `harmonic/cut` coefficients and mixing.

[Dielectric coefficient imports](dielectric-correction.md) convert source
`coul/diel` rows with explicit global charge scaling and per-pair profiles.

[Beck/Pirani/Wang-Frenkel imports](special-radial.md) convert source
pair rows into explicit native radial mixtures with integer WF powers.

[YAFF coefficient imports](yaff-pairs.md) read like/pair LJ or MM3 rows
and retain their Gaussian radius and cutoff conventions.

[MM3 bond imports](mm3-bonds.md) preserve source stiffness/reference
coefficients with a separately supplied Angstrom conversion.

[MOF-FF coefficient imports](mofff.md) convert explicit pair rows and
cosine/buck6d angle phases, retaining their complete parameters.

[UF3 model files](uf3.md) load pair/tensor blocks alongside coordinates
and embed their coefficients for continued protocols.

[Bend-weighted torsion imports](bend-weighted-dihedrals.md) split source
`table/cut` rows into periodic curves and converted angular envelopes.

[Periodic dihedral table imports](dihedral-tables.md) read source section
paths, degree/radian curves and `NOF`, with embedded continuation.

[Spherical dihedral imports](spherical-dihedrals.md) convert three reference
shifts per source term and preserve asymmetric endpoint bending roles.

[Initial bond restraints](initial-bonds.md) import `harmonic/restrain`
stiffnesses and capture a separate fixed reference from each loaded bond.

[Cossq/ring imports](cosine-impropers.md) convert source reference degrees
and preserve the source pair-vector/central-arm geometry.

[Polynomial bond imports](polynomial-bonds.md) read `gromos` and
`quartic/exp` coefficients directly, including signed parameters.

[Dipole restraint imports](dipole-angles.md) retain source ordered roles and
convert `dipole` angular coefficients, with body state supplied explicitly.

[Bond/angle table imports](bonded-tables.md) load local sections named in
source coefficients, convert angular units and embed conservative force tables.

[SPICA angle imports](spica.md) read modern and legacy `spica`/`sdk` rows,
convert equilibrium degrees and retain explicit endpoint pair parameters.

[Text custom dump snapshots](dump-import.md) also support streamed frames, coordinate/image conversion, finite particles and explicit masses.
[DCD snapshots](dcd.md) add binary coordinate trajectories, explicit particle
metadata or point-particle data templates, and tilted-cell reconstruction.

MatterWeave can read LAMMPS data files directly with its native parser.
Supported point-particle styles are `atomic`, `charge`, `molecular`, `full`,
`bond` and `angle`. Import includes masses, particle types and charges,
velocities, molecule IDs, unwrapped positions, orthorhombic/restricted
triclinic cells, image flags, and typed bonds/angles/dihedrals/impropers.
[General triclinic data headers](general-data.md) also rotate coordinates,
velocities, spin and body orientations into the native restricted frame.
Choose native force models explicitly; reading coordinates does not establish
that an entire force field is supported. Native [PDB and XYZ](coordinate-formats.md)
also support explicit mappings, selected models/frames and embedded continuation.
[Extended XYZ](extxyz-import.md) additionally reads declared columns, written
velocities/masses, cell periodicity and typed reference metadata.
[Data-file type labels](type-labels.md) resolve named atom, mass and
topology types, with explicit numeric mappings and saved continuation.

[Pair expression imports](particle-expressions.md) read `lepton`,
`lepton/coul` and `lepton/sphere` coefficient rows into explicit radial
tables. Charge formulas retain imported charges and accept the external
dielectric setting; sphere formulas use imported physical particle radii.
[Switched ZBL imports](zbl.md) read diagonal/PairIJ nuclear coefficients
with separately supplied global inner/outer radii and unit constants.
[Gaussian imports](gaussian-pairs.md) read `gauss` and `gauss/cut`
diagonal/PairIJ rows with optional cutoff fallbacks and signed mixing.
[Expanded LJ imports](expanded-lj.md) preserve source core cutoffs and
signed radial shifts; Coulomb-long coefficient input reads the LJ rows
for explicit composition with the electrostatic model.
[Sphere-expanded LJ imports](sphere-expanded-lj.md) additionally retain
per-particle sphere radii and masses, with explicit core-cutoff fallbacks.
[Smoothed LJ imports](smooth-lj.md) read `lj/smooth` diagonal/PairIJ rows
with per-pair or explicit global inner/outer cutoffs.
[Linear-force-shift imports](linear-force-shift.md) recognize `lj/smooth/linear`
and `morse/smooth/linear`, selecting their source force convention automatically.
[Gaussian angle imports](gaussian-angles.md) preserve component amplitudes and
widths in radians, convert source centers from degrees and take an explicit
Boltzmann constant for dimensional temperatures.
[Meltable bending imports](meltable-angles.md) read `mwlc` energy and reference
temperature coefficients without angle-unit conversion.
[Quartic/MM3/simple Fourier imports](bending-polynomials.md) preserve source
polynomial/frequency coefficients and convert only equilibrium angles.
[Bond-angle cross imports](cross-angles.md) retain ordered endpoint couplings
and convert the final equilibrium angle from degrees.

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

Typed [cosine-squared, cosine-delta and Fourier angles](molecular-angles.md)
also import explicitly matched `cosine/squared`, `cosine/delta` and `fourier`
coefficients. The first two convert equilibrium degrees to radians without
changing K; Fourier coefficients retain their source convention.
Typed [CVFF and inversion impropers](molecular-impropers.md) likewise
require explicitly matched `cvff`, `umbrella` or `fourier` coefficients.
Umbrella degrees become radians; all K factors, CVFF integer parameters
and Fourier all flags retain their source values.
Typed [shifted FENE bonds](expanded-fene.md) import `fene/expand` without
changing its five coefficients and can supply explicit molecular exclusions.
[Integrated colloid pairs](colloid.md) import complete `colloid` PairIJ
tables with interaction diameters and per-row or explicitly supplied cutoffs.
[Surface screening](surface-screening.md) imports `yukawa/colloid`
amplitudes/cutoffs with separately supplied kappa and imported sphere radii.
[Radial mixtures](radial-mixtures.md) import full `morse`, `buck`, `born`,
`yukawa` or `soft` PairIJ tables into individual native pair models.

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
Flag zero point particles use the written mass, carry no spin and can
share the file with flag one bodies; [mixed solvent conventions](mixed-aspheres.md).
[Ellipsoid conventions and runnable NVT example](ellipsoids.md)

Use `"topology": {"types": [1,3]}` to select interactions by their topology
type. Explicit native `coefficients` can replace source coefficient import.
For a uniform bonded model such as FENE, use its native parameters together
with `"topology":"system"`; the source topology type is dropped explicitly.
The source bonds can supply nonbonded exclusions even without spring forces.

Implicit [TIP4P/OPC charge sites](tip4p.md) can select imported `Angles`
through `topology="system"`, converting H-O-H to O-H-H water triples.
Select water angle types explicitly in mixed systems and provide
equilibrium geometry separately.

The `CMAP` section and `crossterms` / `cmap crossterms` count headers are
supported for [CHARMM backbone corrections](cmap.md). Style `cmap` imports
the five ordered atoms and numeric map type with `topology="system"`;
its energy grids come from the separately specified coefficient file.

Finite-body styles other than sphere/ellipsoid, unsupported extra sections
and malformed counts/IDs are rejected.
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

[Binary custom imports](binary-dump.md) decode the corresponding LAMMPS
custom binary format, including revisioned metadata, processor chunks,
legacy layouts and both byte orders. They share the text importer
conversion rules for origins, images, cells and finite-particle fields.

[Binary custom export](binary-export.md) writes native trajectories in
that format through BinaryDumpWriter or CLI `--dump-format binary`,
including full-precision cell vectors and current finite-particle fields.

[GRO input/output](gro.md) also exchanges center velocities and restricted
triclinic cells, using explicit mass_by_name/type_by_name and native unit
scales. Five-column atom labels are metadata; native owners follow rows.

[AtomEye CFG export](cfg-export.md) writes a separate snapshot per file,
including scaled coordinates and optional owner fields. The CLI accepts
--dump-format cfg with a quoted filename wildcard and optional --dump-elements.

[Extended CFG import](cfg-import.md) accepts read_cfg or system format cfg
with explicit periodicity and optional source-unwrapped display recovery.
Physical fields are resolved before saving protocols and checkpoints.

[YAML trajectory export](yaml-export.md) supports --dump-format yaml for
structured native physical snapshots, box/boundary metadata and optional
thermo observations, including duplicate protocol boundary frames.

[YAML trajectory import](yaml-import.md) provides read_yaml/iter_yaml and
system format yaml, with frame selection, explicit missing masses and
resolved physical inputs for complete native checkpoint continuation.
