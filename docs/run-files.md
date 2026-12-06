# Running a simulation from a file

[SNAP inputs](snap.md) accept embedded coefficient vectors or local
coefficient/parameter files, type mappings and chemical/quadratic flags.

[N-M inputs](nm-pairs.md) support uniform wells, split cores and explicit
radial mixtures with source coefficient imports and staged continuation.

[EIM inputs](eim.md) load element/pair files, explicit coordinate masses and
source spline or analytic radial controls with embedded continuation.

[EDIP inputs](edip.md) load analytic element-triplet models, mappings and
environment controls, with embedded continuation after file deletion.

[Vashishta inputs](vashishta.md) load element-triplet potential files or
embedded records, explicit charge conversion and complete image stars.

[Sphere-size LJ inputs](sphere-lj.md) use actual sphere radii, uniform or
typed energies, dimensionless cutoff ratios and source coefficient imports.

[Bond-valence inputs](bond-valence.md) accept complete type-pair rows or
source coefficient imports for scalar and vector site penalties.

[E3B inputs](e3b.md) accept explicit water IDs or oxygen-type inference,
raw coefficients or source presets, and complete molecular image sums.

[Coulomb exclusion inputs](coulomb-exclusions.md) add standalone molecular
corrections with explicit topology, weights and solver composition.

[GROMACS switching inputs](gromacs.md) add standalone or composed LJ
and Coulomb models with separate switching intervals and source imports.

[RelRes inputs](relres.md) add uniform or typed fine/coarse LJ models,
four cutoffs, source mixing and coefficient imports.

[Slater Ewald inputs](slater-ewald.md) add direct long-range finite-charge
models with explicit splitting, reciprocal range and background settings.

[Finite Slater inputs](slater-coulomb.md) add fixed-charge pairs, global
decay length/dielectric and source cutoff mixing.

[MOMB inputs](momb.md) add Morse/dispersion pairs and source imports
with explicit damping and scale settings.

[MDF pair inputs](mdf-pairs.md) add tapered LJ, A/B and Buckingham models,
pair-specific inner/outer cutoffs, mixing and source coefficient imports.

[Born/Gaussian, Pedone and fluid inputs](fluid-radial.md) add four radial
laws, typed source imports and geometric/arithmetic/sixth-power mixing.

[Dielectric correction inputs](dielectric-correction.md) add standalone or
typed implicit-solvent charge profiles and source coefficient imports.

[Additional radial inputs](special-radial.md) add Beck, Pirani and
Wang-Frenkel standalone/typed laws with source coefficient imports.

[YAFF pair inputs](yaff-pairs.md) add switched LJ/MM3 models, typed
Gaussian radii, Ewald settings and source coefficient imports.

[MM3 bond inputs](mm3-bonds.md) add typed quartic stretching, explicit
Angstrom length conversion and source coefficient imports.

[MOF-FF inputs](mofff.md) add typed Gaussian charge pairs and cosine/
endpoint angles, including source coefficient imports.

[UF3 inputs](uf3.md) accept embedded radial/tensor coefficients or local
model files with element mapping and complete periodic images.

[Bend-weighted table inputs](bend-weighted-dihedrals.md) add per-type
quadratic envelopes and combined source `table/cut` imports.

[Periodic torsion table inputs](dihedral-tables.md) add local or embedded
cyclic curves, `NOF`, source imports and explicit mean-torque projection.

[Spherical dihedral inputs](spherical-dihedrals.md) add typed coupled
torsion/bend expansions and source term conversion.

[Initial bond restraints](initial-bonds.md) capture omitted per-bond
references from the loaded state and embed them for continued protocols.

[Cossq and ring inputs](cosine-impropers.md) add typed pair-vector and
three-angle impropers with direct source coefficient imports.

[Polynomial bond inputs](polynomial-bonds.md) add typed GROMOS and
quartic/exponential coefficients with direct source import.

[Dipole angle inputs](dipole-angles.md) supply ordered molecular roles,
body moments and explicit/imported restraint coefficients.

[Molecular table inputs](bonded-tables.md) accept embedded arrays, selected
local sections or source coefficient imports, with linear/spline forces.

[SPICA inputs](spica.md) supply explicit named pair coefficients and endpoint
cores; source `spica`/`sdk` angle imports embed converted parameters.

A run file describes the initial state, interactions, and integration time
in reduced units. Supply its path to `matterweave --input FILE`. The module
entry point `python3 -m matterweave` accepts the same options. Start with the
[periodic pair input](../examples/periodic-pair.json).

| JSON field | Meaning |
| --- | --- |
| `version` | Required integer, currently 1. |
| `positions` | Required nonempty array of unwrapped Cartesian vectors, one per particle, unless imported through `system`. |
| `system` | Import local LAMMPS data/custom dump, DCD, PDB, XYZ or extended XYZ, with explicit state and coefficient options. [Import fields](system-import.md), [DCD](dcd.md), [extended XYZ](extxyz-import.md), [named data types](type-labels.md) |
| `potentials` | Required object containing the interactions below, or a list of objects with a `style` field. An empty object/list gives free motion. |
| `box` | Three positive cell lengths with origin at zero. Omit for open boundaries on the Python backend. |
| `tilts` | Optional `[xy,xz,yz]` restricted triclinic tilts, default zero. Requires `box`. |
| `periodic` | Optional three booleans for periodic lattice directions, default all true. Requires `box`. |
| `velocities` | One Cartesian velocity per particle. Defaults to zero. |
| `masses` | Positive scalar shared by all particles, or one positive mass per particle. Defaults to 1. |
| `types` | One positive integer particle type per row. Defaults to type 1 for all particles. |
| `charges` | One finite charge per row. Defaults to zero. Coulomb conversion constant is one. |
| `dt`, `steps` | Positive timestep and nonnegative integer step count. Defaults are 0.002 and 20. Command-line values override these fields for the current run. |
| `special_bonds` | Optional nonbonded weights for pairs connected by one, two, or three bonds. |
| `constraints` | RATTLE distances for fixed-cell NVE/NVT/Langevin and projected minimization. |
| `minimize` | Optional cg/sd/quickmin/fire/hftn relaxation before dynamics. An empty object selects the defaults. |
| `thermostat` | Optional `langevin` or separate center/internal `langevin_drude` heat bath; [Drude fields](drude-baths.md). |
| `integrator` | Optional built-in Brownian or fast-forward dynamics with embedded noise/parameters; automatically selects NumPy. [Settings and phase](brownian.md) |
| `nvt` | Optional fixed-volume Nose-Hoover temperature control on NumPy. |
| `stages` | Optional sequential minimization and dynamics stages on NumPy. |
| `npt` | Optional temperature and pressure control, with linear target ramps, for a periodic box on NumPy. Choose at most one of `thermostat`, `nvt`, and `npt`. |

Bonded topology uses
zero-based rows in `positions`. The following are valid entries within
`potentials` for a system with at least four particles.

```json
{
  "lennard_jones": {"epsilon": 1, "sigma": 1, "cutoff": 2.5, "skin": 0.3},
  "bonds": {"bonds": [[0, 1], [1, 2], [2, 3]], "stiffness": 30, "length": 1.2},
  "angles": {"angles": [[0, 1, 2]], "stiffness": 8, "theta0": 1.92},
  "dihedrals": {"dihedrals": [[0, 1, 2, 3]], "terms": [[1.2, 3, 0.52]]}
}
```

An empty `lennard_jones` object uses unit epsilon and sigma, cutoff 2.5,
and zero skin. Angles and dihedral phases are in radians. Bonded neighbors receive
the full pair interaction by default. With `--backend numpy`,
supply a periodic box. You can use bonded terms alone or add a Lennard-Jones
or additional [native interactions](native-coverage.md). For example, the following replaces the entire
`potentials` object with a short-range repulsive interaction.

```json
{"tabulated_pair": {"radii": [0.25, 0.5, 1, 1.5, 2],
                    "energies": [3.0625, 2.25, 1, 0.25, 0],
                    "forces": [3.5, 3, 2, 1, 0]}}
```

The entries sample `U = (2-r)^2` and `F = 2(2-r)`. Supply more samples
where your model varies rapidly. [Force and interpolation conventions](reference.md)

Set `"cutoff_mode": "force_shift"` inside either LJ potential object for
continuous energy and force at the cutoff. Set `"interpolation": "hermite"`
inside `tabulated_pair` to derive forces from a cubic energy interpolant.
LJ also accepts `"cutoff_mode": "quadratic_shift"`, the quadratic
shift used with [smooth dipolar interactions](dipole-shifted.md).
The defaults remain `"energy_shift"` and `"linear"`, respectively.
Both options survive checkpoint and restart. [Conventions and validation](engine-validation.md)

## Native molecular and material models

[Bond-angle cross terms](cross-angles.md) use `cross_angles`, preserving
ordered endpoint parameters in explicit or imported `cross` coefficient rows.

[Quartic, MM3 and real Fourier bending](bending-polynomials.md) use
`quartic_angles`, `mm3_angles`, and `simple_fourier_angles`, with typed
coefficients or source angle imports.

[Meltable chain angles](meltable-angles.md) use `meltable_wormlike_angles`
with typed two-state energies or imported `mwlc` coefficients.

[Gaussian angular mixtures](gaussian-angles.md) use `gaussian_angles` with
typed component arrays or imported `gaussian` angle coefficients.

[Linear-force-shift imports](linear-force-shift.md) select force-shifted LJ
and Morse automatically for source `lj/smooth/linear` and `morse/smooth/linear`.

[Smoothed LJ pairs](smooth-lj.md) use `smooth_lj` or `smooth_lj_mixture`,
with raw/shifted energies, independent inner/outer cutoffs, typed mixing
and source coefficient import.

List form allows multiple interactions of the same style and arbitrary
combinations of registered native terms:

```json
"potentials": [
  {"style": "lennard_jones", "epsilon": 0.2, "sigma": 1, "cutoff": 2.5},
  {"style": "ewald", "cutoff": 3, "alpha": 0.8, "kmax": 7},
  {"style": "typed_bonds", "bonds": [[0, 1, 1], [1, 2, 2]],
   "coefficients": [[1, 50, 1], [2, 80, 1.2]]}
]
```

Use `pppm` for the native FFT long-range solver, with explicit `mesh`, `order`,
`alpha` and `cutoff`. [Mesh convergence, force schemes and supported ensembles](mesh-electrostatics.md)

Both `ewald` and `pppm` accept `slab_factor` (normally 3) with top-level
`"periodic":[true,true,false]`. This adds vacuum in the reciprocal z
direction and a conservative slab correction while retaining the physical
open-z bounds. [Example, charge backgrounds and convergence](slab-electrostatics.md)

`dipole_pppm` adds native FFT charge/dipole forces and body torques, with
the same top-level body data as `dipole_ewald`. Both dipolar solvers accept
`slab_factor` for open-z slabs. Charged dipolar slabs require explicit
`neutralizing_background:true` and retain the full density-moment correction.
[Mesh controls, body example and pressure conventions](polar-mesh.md)

Use `class2_lj`, `class2_bonds`, `class2_angles`, `class2_dihedrals` and
`class2_impropers` for native Class II force fields, including all bonded
cross terms and complete coefficient-section import.
[Imported molecular example and coefficient conventions](class2.md)

`gayberne` supports ellipsoid mixtures with top-level `semiaxes`,
`quaternions` and `angular_momenta`, or native ellipsoid data import.
NVE and Nose-Hoover NVT/NPT include rotation; `--body-temperature`
reports temperature over translation and spin. Ellipsoid NPT supports all
four pressure modes with a full-body thermostat and center pressure.
[Conventions, example and validation](ellipsoids.md)

Use `dipole_cut` with `cutoff` and body-coordinate `dipoles` rows
`[type,mux,muy,muz]` for charge/dipole pair interactions. `dipole_field`
uses the same rows and a uniform `field` vector. Both require the existing
quaternion-based body representation, including equal semiaxes for spheres.
[Polar-fluid example, pressure conventions and validation](dipoles.md)

File-based EAM, SW and Tersoff styles accept a local `file` path relative to
the run file. For example, `{"style":"eam","file":"CuNi.eam.alloy",
"format":"setfl","type_elements":[[1,"Cu"],[2,"Ni"]]}` maps particle
types to file elements. Imported tables are embedded in checkpoints, including
protocol checkpoints. Values retain their file units; no mass, time or
temperature conversion is automatic. See [supported styles, coefficient
definitions and limitations](native-coverage.md).

For EAM, `"array_backend":"numpy"` selects the optional array force path
when using array dynamics, such as CLI `--backend numpy`. The default EAM
force path is `"reference"`; selecting an array integrator alone does not
accelerate it. [EAM geometry and checkpoint scope](eam-numpy.md).

Add `"constraints":{"bonds":[[0,1,1.0],[1,2,1.2]]}` at top level to hold
these two distances fixed. The integrator projects positions and velocities
and subtracts two constraint degrees of freedom from temperature. Fixed-cell
NVE, NumPy NVT, Langevin baths and projected point-particle minimization
support constraints. [Relaxation conventions](constrained-minimization.md).
Incompatible combinations fail before simulation output opens.
[Complete charged, constrained example](../examples/native-charged-chain.json)

## Type-dependent Lennard-Jones interactions

Run the [two-species input](../examples/lj-mixture.json) with
`matterweave --input examples/lj-mixture.json`. Its `types` array assigns
the four input rows to species 1, 2, 2, and 1. The `masses` array specifies
the mass of each particle independently.

Under `potentials.lennard_jones_mixture`, each row in `coefficients` gives
`[type_i, type_j, epsilon, sigma, cutoff]`. Supply a diagonal row for each
species. An explicit cross row sets the interaction in both directions.
Omit the cross row to derive all three coefficients using `mix`. Choose
`geometric` (default), `arithmetic`, or `sixthpower`. The Python and NumPy
backends accept any number of species. [Mixing and cutoff conventions](reference.md#lennard-jones-mixtures)

## Excluding or scaling bonded neighbors

Add this top-level field to exclude pair interactions between particles one
or two bonds apart and apply half the pair force and energy at three bonds.

```text
"special_bonds": {"lj": [0, 0, 0.5]}
```

Harmonic, typed, FENE and Morse bond topology supplies the connections. To add
connections without adding spring forces, supply their zero-based row pairs
in `special_bonds.bonds`. Include each connection once across both lists.
The `lj` weights apply to Lennard-Jones, LJ mixtures, tabulated and other
short-range pair forces. Add `"coul": [0,0,0.5]` for separate electrostatic
weights; omitted weight triples default to one. Many-body models do not
apply these pair exclusions.
Both single-node backends support this setting and NumPy checkpoints save it.
[Complete folded-chain input](../examples/weighted-chain.json) and
[shortest-path and force conventions](reference.md#special-bond-weights)

## Relaxing a structure before dynamics

Run `matterweave --input examples/relax-chain.json` to relax a distorted
four-bead chain and then integrate 20 steps. Its top-level minimization field is

```text
"minimize": {"ftol": 1e-6, "etol": 0, "maxiter": 500, "maxeval": 5000, "dmax": 0.1}
```

To save only the relaxed configuration, run

```sh
matterweave --input examples/relax-chain.json --backend numpy --steps 0 --checkpoint relaxed.npz
```

Relaxation uses the serial conservative forces. The resulting coordinates
and the input velocities become frame zero for either single-node dynamics
backend. The CLI writes the stopping reason, iterations, evaluations, energy,
and force norm to standard error. The CSV starts with the accepted state.
A limit or stalled search also returns the last accepted coordinates and
continues with the requested dynamics. Checkpoints resume at the saved MD
step. [Convergence settings and Python API](reference.md#energy-minimization)

## Heating, cooling, and equilibration

Add this top-level field to equilibrate at temperature 1.25 with damping
time 0.1 in reduced units.

```text
"thermostat": {"style": "langevin", "temperature": 1.25, "damp": 0.1, "seed": 35273}
```

To cool to 0.4 over 5000 steps, add `"final_temperature": 0.4` and
`"ramp_steps": 5000` inside the thermostat object. The ramp starts at absolute
step zero and holds the final target thereafter. Supply `"particles": [0, 3, 4]`
to couple only those particle rows to the bath. Other particles can still
exchange energy through their interactions. Set `"zero": true` to remove
the group's mean random force each step.

For ellipsoid systems add `"angmom":1.0` inside `thermostat` to include
rotational damping and thermal noise. The positive factor sets the
rotational relaxation rate to `angmom/damp`; omitting it leaves spin
unthermostatted. `particles` selects the same particles for translation
and rotation. `zero` affects only translational noise.
[Body-frame convention and validation](ellipsoids.md)

For spheres represented by `radii`/`angular_velocities`, use `"omega":true`
inside `thermostat` to thermostat spin with the spherical `10/3` factor.
Alternatively, a top-level `nvt` object thermostats translation and spin
over `6*N` degrees of freedom. Both support ramps, contact history and
exact restart. [Sphere baths and staged example](sphere-contacts.md)
Sphere systems also accept the existing `npt` object in all four pressure
modes. The full-body thermostat includes spin; mechanical pressure uses
center translation and the complete contact virial. Radii remain fixed.
[Pressure example and conventions](sphere-contacts.md)

Use `matterweave --input run.json --backend numpy --temperature` to append
the measured whole-system temperature to the CSV. It includes all 3N
translational degrees of freedom and fluctuates even at equilibrium.
Independent distance constraints subtract their degrees of freedom.
Thermostatted dumps include the bath contribution in their forces.
[Integration and validation](reference.md#langevin-dynamics)

## Constant-pressure dynamics

Add an `npt` object to a periodic run to let the density respond to a target
pressure. The four parameters use reduced units. Both damping times are in
units of simulation time. Temperature and damping times must be positive.

```json
{"temperature": 1.3, "pressure": 2.0, "tdamp": 0.12, "pdamp": 0.75}
```

The [64-particle liquid input](../examples/npt-liquid.json) shows the object
in context. Install the `arrays` extra. The command selects NumPy automatically.

```sh
matterweave --input examples/npt-liquid.json --temperature --pressure \
  --dump liquid.dump --dump-every 10 --checkpoint liquid.npz > liquid.csv
matterweave --resume liquid.npz --steps 100 --temperature --pressure > continued.csv
```

NPT output includes instantaneous `volume` and `density` (total mass divided
by volume). NPT requires a fully periodic cell without RATTLE constraints,
except `axes` mode permits nonperiodic inactive directions;
`iso` and `aniso` require orthorhombic cells. Dump bounds follow the box at each saved step. The final row of
the first CSV and the initial row of the continuation describe the same state.

Add `"mode":"aniso"` inside `npt` to control the three box lengths
independently under the same scalar pressure. Omitting it preserves isotropic
NPT. Add `"mode":"tri"` to control all three lengths and all three tilts
with scalar normal pressure and zero external shear stress. All modes
support chains, ramps, protocols and exact restart.
[Independent-axis equations, limits and validation](anisotropic-pressure.md)
and [six-component cell dynamics](triclinic-pressure.md).

Use `"mode":"axes"`, `"axes":["x","y"]` and optional
`"couple":"xy"` to select lengths and preserve coupled length ratios.
Valid coupling choices are none, xy, xz, yz and xyz; coupled directions
must all be selected and periodic. Other lengths stay fixed. Inactive
directions can be open. This mode supports point particles, spheres and
ellipsoids, chains, ramps, protocols and exact restart.
[Selected-axis equations and the partial-axis MTK work convention](axis-pressure.md).

For nonhydrostatic loading, select `"mode":"stress"` and provide six
`deviatoric` components in xx,yy,zz,xy,xz,yz order, with zero diagonal
trace. Optional `reference_reset_steps` refreshes the strain reference
during large deformations. [Reference-cell work and validation](stress-control.md)

`"mtk":false` explicitly disables the MTK terms; the default is `true`.
This changes the ensemble's volume measure and is primarily useful for
matched reference controls. For ellipsoid rotation, see the
[center-pressure and rotational conventions](ellipsoids.md).

### Heating, cooling, compression, and expansion

Add `final_temperature`, `final_pressure`, or both, together with a positive
integer `ramp_steps`. Targets vary linearly from their initial values at
absolute step zero to the final values at `ramp_steps`, then stay at their
final values. An omitted final target keeps that quantity constant.
Actual temperature and pressure fluctuate and respond to these targets.

```json
{
  "temperature": 1.3, "pressure": 2.0, "tdamp": 0.12, "pdamp": 0.75,
  "final_temperature": 1.56, "final_pressure": 2.4, "ramp_steps": 100
}
```

The [liquid ramp example](../examples/npt-ramp.json) heats and compresses over
100 steps. A checkpoint retains the full schedule and its absolute step.
The commands below split it at step 40 and continue through step 120,
including 20 steps with the final targets held constant.

```sh
matterweave --input examples/npt-ramp.json --steps 40 --temperature --pressure \
  --checkpoint ramp.npz > ramp-first.csv
matterweave --resume ramp.npz --steps 80 --temperature --pressure > ramp-rest.csv
```

## Measuring pressure

For a periodic liquid or molecular system, append `--pressure` to the run or
restart command. The CSV adds `pressure,pxx,pyy,pzz,pxy,pxz,pyz` after the
energy columns and optional temperature. Each row uses its own completed
velocities and conservative virial, plus the continuous constraint-force
virial when RATTLE is active.

```sh
matterweave --input examples/weighted-chain.json --backend numpy --pressure
```

For tensile-positive stress, reverse the sign of the corresponding pressure
component. [Tensor conventions and Python API](reference.md#pressure-and-stress)

## Trajectory output and restart

```sh
matterweave --input examples/periodic-pair.json --backend numpy \
  --dump pair.lammpstrj --dump-every 10 \
  --checkpoint pair.npz --checkpoint-every 25 > energies.csv
```

Add `--dump-format dcd` for [binary DCD output](dcd.md). It writes unwrapped
float32 coordinates at a fixed interval relative to the initial step, with
cell geometry and without forcing a final off-interval frame. Protocol output
uses unknown physical time (`dt=0`) and retains the first snapshot at a repeated
stage-boundary step. The following text-dump conventions apply to the default
`--dump-format lammps`.

The CSV contains whole-system energies for the initial state and every
completed step. The dump contains the initial state, completed steps
divisible by the requested interval, and the final state. The default dump
interval is one. Each snapshot contains one-based IDs in input order, the
supplied particle types, unwrapped coordinates, velocities, and forces at 17 significant
digits. Particle row 0 is dump ID 1. Nonzero charges add a `q` column.
Bounds preserve periodic flags and triclinic tilts. Constrained runs report
conservative forces in dumps. These columns and bounds follow the LAMMPS native text format.
[LAMMPS dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst)
and [custom dump writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp)

For restart, use the NumPy checkpoint. It stores masses, types, charges, interactions,
the timestep, and a complete state, and is replaced atomically at the
chosen interval and final step. A trajectory opens as a new file and flushes
each complete frame. Give each continuation a fresh trajectory path. The
first resumed frame repeats the saved step.
If force evaluation fails mid-run, the command exits with an error and reports
the last completed step and the most recent checkpoint written in that run.

```sh
matterweave --resume pair.npz --steps 100 --dump continuation.lammpstrj \
  --dump-every 10 --checkpoint pair.npz --checkpoint-every 25 > continuation.csv
```

## Replay the periodic pair in LAMMPS

Save the following as `replay.lmp` beside `pair.lammpstrj` and run
`lmp -in replay.lmp`. It imports the first snapshot with its atom IDs, then
recomputes the forces and total energies from the coordinates and velocities
of each recorded frame. The mass and pair coefficients match the input above.

```text
units lj
atom_style atomic
region cell block 0 8 0 8 0 8 units box
create_box 1 cell
mass 1 1
read_dump pair.lammpstrj 0 x y z vx vy vz add keep
pair_style lj/cut 2.5
pair_coeff 1 1 1 1
pair_modify shift yes
thermo 1
thermo_style custom step pe ke etotal
thermo_modify norm no format float %.17g
dump check all custom 1 replay.dump id fx fy fz
dump_modify check sort id format float %.17g
rerun pair.lammpstrj dump x y z vx vy vz
```

With the supplied input, LAMMPS 22 Jul 2025 Update 4 replayed all 11 frames,
including the first particle crossing the periodic boundary. Its largest
force-component difference from the NumPy trajectory was 1.48e-14. The largest
whole-system energy difference from the 12-significant-digit CSV was 4.36e-13.
At step zero the pair separation is 1.2 and the analytic shifted potential
energy is -0.874648396447076 in reduced units.

## Fixed-volume NVT and thermostat chains

The `nvt` object requires `temperature` and `tdamp`. It accepts `tchain`
(default 3), `tloop` (default 1), and an optional `final_temperature` with
`ramp_steps`. Choose at most one of `thermostat`, `nvt`, and `npt`.
NVT selects the NumPy backend automatically unless a backend was explicitly
requested. [Runnable NVT liquid](../examples/nvt-liquid.json)

For a single NVT or NPT run with constant targets, add `--extended-energy`
to append the extended-system energy to the CSV. The diagnostic includes
thermostat coordinates, and in NPT also pressure-volume and piston terms.
It continues across checkpoints. Ramps, protocols, and other integrators
are not accepted with this CLI option. [Diagnostic conventions](reference.md#nose-hoover-chains-and-fixed-volume-nvt)

```json
"nvt": {"temperature": 0.8, "tdamp": 0.12, "tchain": 3,
        "final_temperature": 1.3, "ramp_steps": 1000}
```

For NPT, add `tchain`, `pchain`, `tloop`, or `ploop` to the existing `npt`
object. Their defaults are 1 to preserve existing simulations. Every chain
length and substep count must be a positive integer. Checkpoints retain all
chain rates and accelerations. [Numerical conventions](reference.md#nose-hoover-chains-and-fixed-volume-nvt)

## Rotating spheres and granular contacts

Supply positive per-particle `radii` and optional `angular_velocities`.
Native potential style `granular` supports Hooke/Hertz contact, damping,
friction and tangential history. Sphere runs support fixed-cell NVE,
rotation output, imported LAMMPS sphere data, protocols and exact restart.
[Complete input and contact conventions](sphere-contacts.md)

## Planar confinement

For nonperiodic confinement, potential style `planar_wall` accepts `face`,
fixed `position`, `method` (`lj93`, `lj126`, `lj1043`, `harmonic`, `morse`
or `colloid`) and the corresponding strength/length parameters. Add
separate walls for different faces. `particles` selects rows; colloid
walls additionally require positive radii. `allow_periodic` explicitly
permits a periodic normal direction. Choose `virial_mode` for reference
wall traction or fixed-wall coordinate work.
[Complete input, cutoff and pressure conventions](planar-walls.md).

`tabulated_wall` accepts inline `distances`, `energies`, `forces` arrays,
or `file` and `section`. Interpolation defaults to conservative `hermite`;
`linear`/`spline` reproduce LAMMPS table interpolation with optional
`resolution` and endpoint `force_derivatives`. The same face, position,
selection and virial options apply. File samples are embedded before
running; checkpoints do not need the source files.
[Table and cutoff conventions](tabulated-walls.md).

`expression_wall` takes an `expression` string and optional `parameters`
name/value pairs. `outside_harmonic_wall` takes `epsilon` and optional
`cutoff` (null means an unbounded exterior restraint). Both use the same
face, position, selection and virial options. Outside restraints allow
signed inward distances and exert no force on the interior side.
[Formula syntax, outside bands and reference differences](expression-walls.md).

`region_wall` combines a `region` object (`shape` sphere/plane/block/cylinder/cone/prism/ellipsoid)
and a nested radial `wall` specification (planar/table/expression style).
Set `particles` and `virial_mode` on the outer object. Regions are fixed;
interior multiface contacts and exterior edges/corners are supported.
Nested wall-table paths are relative to the run file and are embedded
before checkpointing. [Complete geometry and work conventions](region-walls.md).

Region shape `open` wraps a primitive `region` object and an `open_faces`
array. `mode` is `reference` for source contact selection or `sum` for
additive bounded-face energies. Remaining surfaces act on both sides.
[Face numbers, passage and energy conventions](open-regions.md).

Region shape `moving` wraps a primitive or open `region`, with numeric
or formula-valued `displacement` and `angle`, a rotation `origin`/`axis`,
optional numeric `parameters` and `start_step`. Formulas use
`s=global_step-start_step`; rates are per step. The full pose and phase
are embedded in checkpoints. [Motion and physical-work units](moving-regions.md).

`reflecting_walls` takes `walls` face/position pairs, optional `particles`
and `mode` single/fold. It acts after drift before new force evaluation,
with zero continuous wall energy/force/virial. Controlled normals must
be nonperiodic. Hard reflection requires dynamics without RATTLE.
[Face order, repeated crossings and pressure conventions](reflection.md).

`thermal_walls` uses the same face/position pairs, with `temperature`, a
positive integer `seed`, `method` diffusive/maxwell/cll, tangential
`velocity` and `accommodation` (scalar, or three Cartesian CLL values).
Only single-pass collision backtracking is supported. Parameters and
the absolute step preserve future random collisions after restart.
[Conditional laws, coefficient ranges and source differences](thermal-walls.md).

`granular_sds` and `granular_sds_plane` add modular sphere contact
resistance. Choose normal `method` hooke/hertz, `damping` none/velocity/
mass_velocity/viscoelastic, sliding `tangential` linear_history/mindlin,
optional `rolling` triple and `twisting` triple or `"marshall"`.
Triples are stiffness/damping/friction. Sliding damping is a ratio of
normal damping; history is always enabled for these styles. Plane axis,
position, side, conveyor velocity and selection follow `granular_plane`.
[Full equations, contact memory and restart](granular-resistance.md).

`material_contact` and `material_plane` replace the explicit normal spring
coefficient with `young_modulus`, `poisson_ratio` and optional positive
`surface_energy` for DMT adhesion. They default to Mindlin sliding with
material-derived tangential stiffness; all modular rolling/twisting options
apply. Modular `damping` also accepts tsuji/coeff_restitution, interpreting
`normal_damping` as restitution in [0,1], without adhesion.
[Material compliance, adhesion and collision conventions](material-contacts.md).

`jkr_contact` and `jkr_plane` use the same elastic parameters and modular
options, with strictly positive `surface_energy` and retained tensile
contact after separation. Active contact rows, even with zero spring values,
survive checkpoints and protocol stages through future pull-off.
[JKR branch, detachment and energy conventions](jkr-contacts.md).

`periodic_images` wraps a nested `pair` specification for a supported
finite pair, EAM/ADP, neural or Ewald/PPPM/dipolar model. It sums every periodic real image, including
self-image energy and pressure, beyond the minimum-image cell-size limit.
Optional `max_images` bounds candidate translations per particle pair.
Wrapped Ewald/PPPM/DipoleEwald accept inner or inherited top-level
`special_bonds`, subtracting one nearest bare pair while retaining periodic
replicas. Finite image pairs still reject these selections; topology that
selects a periodic copy remains unsupported.
[Molecular correction and source conventions](image-exclusions.md).
[Supported pairs, counting, geometry and cost](periodic-images.md).
[Long-range corrections and self-dipole torque](longrange-images.md).
[EAM/ADP density, angular moments and excluded types](metal-images.md).
[Separate funcfl alloy files, grids and dependency tracking](funcfl-alloy.md).
[Neural image environments and atomic diagnostics](neural-images.md).

## Charge equilibration

Native [charge equilibration](charge-equilibration.md) uses potential style
`qeq`, with `method` equal to `point` or `shielded`. Inline type coefficients
or relative parameter files are supported. Equilibrated charges propagate
through minimization, every dynamics frame, dumps, stage transitions and
restart files.

Native [ACKS2](acks2.md) uses style `acks2`, inline
`coefficients=[[type,chi,eta,gamma,bcut],...]` and `bond_softness`,
or a relative `file` containing those parameters. ReaxFF reads the
kinetic parameters from its own force field when
`"charge_method":"acks2"` is set. Both provide complete charge energies;
compose them with charge-independent interactions. Each disconnected
kinetic component is neutral.

Styles `qtpie` and `qeq_relative` provide [Gaussian-overlap charges](overlap-charges.md).
Use inline `[type,chi,eta,gamma,alpha]` coefficients, or `file` together
with `gaussian_file`. ReaxFF accepts those charge methods with
`gaussian_exponents=[[type,alpha],...]` or a relative `gaussian_file`.
`field` and `field_scale` control uniform relative electric fields.
The native conservative energy includes effective electronegativity and
its derivatives; the linked conventions explain differences from the
reference charge-fix/pair-energy combination.

Styles `streitz` and `slater_qeq` accept `[type,chi,eta,zeta,qcore]`
coefficients or a relative Streitz parameter `file`, with optional
`type_elements`. `summation`, `alpha` and `taper_width` select the Slater
cutoff law. `particles` can select equilibrated row indices while other
charges remain fixed. `streitz` supplies the complete electrostatic part;
add the separately fitted short-range EAM/material model explicitly.
[Equations, units and charge-fix distinctions](streitz.md).

Style `ctip` reads `[type,chi,eta,gamma,qmin,qmax,omega]` coefficients or
a relative CTIP parameter `file`. Charge bounds are soft quadratic
penalties; `max_cycles` controls the nonlinear charge solve, and
`max_iterations` each inner quadratic solve. Compose with the fitted
short-range EAM/FS potential explicitly.
[Complete model and reference conventions](ctip.md).

Style `comb` reads second-generation COMB triplets from a relative `file`
with explicit `type_elements`, or inline `records`. It minimizes the
complete nonlinear charge energy; `equilibrate_charges=false` selects
fixed charges. `particles` selects particle IDs and `total_charge` their
sum. Choose `coulomb_mode="energy_shift"` or `"force_shift"` explicitly
when changing the default source energy convention. All coefficients
and choices are embedded for continuation.
[Units, source differences and branch limits](comb.md).

Styles `linear_plastic` and `nonlinear_plastic`, with corresponding
`_plane` wall styles, retain maximum-overlap contact memory alongside
sliding/rolling/twisting springs. They accept the existing modular
friction and damping options. The linear law sets loading/unloading
stiffness and plastic range; the nonlinear law sets material modulus,
plastic fraction and force exponents. [Equations and units](plastic-contacts.md).

Style `mdr` shares volume, confinement and radius-growth memory across all
particle contacts and optional `walls`. Material inputs are `young`,
`poisson`, `yield_stress`, `surface_energy`, `bulk_trigger` and
`normal_damping`. `damping_type` selects `1` or `2`. Modular sliding,
rolling and twisting options are supported. Each fixed plane wall is
`[axis, position, side, surface_energy, tangential_velocity]`; `null`
surface energy inherits the particle value. Use one MDR model including
all walls. [Complete example, state and source conventions](mdr.md).

Style `cmap` accepts `crossterms` rows containing five ordered particle
IDs and a map type. Choose an unchanged CHARMM `file` or embedded `maps`
containing `[type, 24_by_24_energy_grid]` entries. `energy_scale` multiplies
the complete response. With a molecular `system`, `topology="system"`
imports its `CMAP` section; numeric type selection is supported. The
coefficient file and topology are embedded for continued runs.
[Complete example, interpolation and units](cmap.md).

Styles `class2_p6_angles`, `class2xe_angles` and `class2xe_dihedrals`
retain typed `angles`/`dihedrals` and per-type `coefficients`. Cross
fields follow their source order, with native angles in radians.
For imported systems, select `lammps_coefficients="class2/p6"` or
`"class2xe"` to include the matching main and cross sections.
[Complete example, schemas and dissociation behavior](class2-extended.md).

Styles `charmm_force_switch`, `coulomb_shifted_force` and
`charmm_force_switch_dihedrals` add the CHARMMFSW force laws with a
conservative integrated LJ energy. Pair coefficients retain the CHARMM
six-value rows. Torsions add `inner`, `cutoff` and optional
`coulomb_cutoff` (`null` for bare 1-4 charges with Ewald/PPPM).
Imported pair/dihedral coefficients use `"lj/charmmfsw"` / `"charmmfsw"`.
[Complete example, source energy audit and charge units](charmm-force-switch.md).

Style `tip4p_charges` accepts `waters` rows `[oxygen,hydrogen,hydrogen]`,
explicit equilibrium `distance`, `bond_length`, `angle` (radians), and
a nested charge-only `electrostatics` model. With imported data,
`topology="system"` converts H-O-H `Angles` to these water triples;
`topology={"types":[1]}` selects water angle types. Molecular weights
apply inside the charge kernel. Add physical-site LJ separately.
Style `electric_field` accepts a three-vector `field`, optional
`particles`, and `virial_mode` (`"none"` or `"position"`). Nest it in
another `tip4p_charges` entry to apply the field at the same M sites.
[Complete example, rigid constraints and units](tip4p.md).

Style `mie` accepts `epsilon`, `sigma`, `repulsive`, `attractive`,
`cutoff` and `cutoff_mode`. Style `mie_mixture` accepts `coefficients`
rows `[type_i,type_j,epsilon,sigma,repulsive,attractive,cutoff]` and
`mix` (`"geometric"`, `"arithmetic"`, `"sixthpower"`). Imported
systems may use `lammps_coefficients="mie/cut"` and a fallback cutoff.
Both support molecular exclusions and complete periodic images.
[Complete example and stable power conventions](mie.md).

The `coulomb` style also accepts `method="wolf"`, with `alpha`, `cutoff`
and `dielectric`. It retains the source's shifted force and Wolf self
energy, while reporting the conservative pair integral. Molecular weights
subtract bare Coulomb corrections. [Complete example and source-energy
audit](wolf.md).

Additional typed proper styles are `multi_harmonic_dihedrals`,
`nharmonic_dihedrals`, `quadratic_dihedrals`, `helix_dihedrals`,
`cosine_squared_restricted_dihedrals` and `cosine_shift_exp_dihedrals`.
Each accepts typed `dihedrals` and flat per-type `coefficients`.
Imported molecular topology supports matching source coefficient styles;
degree targets convert to radians and the source nharmonic count is
removed. [Complete example, schemas, poles and source audit](proper-torsions.md).

Additional typed angle styles are `cosine_periodic_angles`,
`cosine_shift_angles`, `cosine_shift_exp_angles` and
`cosine_squared_restricted_angles`. Each accepts typed `angles`, flat
per-type `coefficients`, and matching imported source coefficients.
Native targets are radians; periodic sign/multiplicity are integers.
[Complete example, schemas and collinear limits](bending-extensions.md).

Additional typed bond styles are `fene_nm_bonds`, `nonlinear_bonds`,
`shifted_harmonic_bonds`, `cut_shifted_harmonic_bonds` and
`gaussian_bonds`. Each accepts typed `bonds` and per-type `coefficients`,
with matching source import. Gaussian rows are
`[type,kBT,[[amplitude,width,center],...]]`; its energy parameter is
fixed independently of the thermostat. [Complete example, core offsets,
domains and physical-unit conversion](bond-extensions.md).

Styles `expression_bonds`, `expression_angles` and `expression_dihedrals`
accept typed topology and expression `coefficients`. Bond/angle rows
are `[type,reference,formula]`; torsion rows are `[type,formula]`.
Optional `parameters` supplies finite name/value pairs. Bond/angle
`auto_offset` defaults to true. Imported coefficients use `"lepton"`;
angle reference degrees convert to radians. [Complete example, relative
coordinates, positive torsion branch and expression syntax](bonded-expressions.md).

Style `expression_pair` accepts a mathematical `expression`, `cutoff`,
optional named `parameters`, `cutoff_mode` and `search`. Use expression
children in `radial_mixture` for explicit typed assignments, including
`lammps_coefficients="lepton"` with imported Pair/PairIJ data.
[Complete example, domains, shifts and image sums](pair-expressions.md).

Styles `charge_expression_pair` and `sphere_expression_pair` add live
`qi,qj` or `radi,radj` formula inputs. Charge expressions accept positive
`dielectric` (default one); sphere expressions require system `radii`.
Typed imports use `lammps_coefficients="lepton/coul"` or `"lepton/sphere"`.
An imported charge table also accepts `dielectric`. [Complete example,
units, weights and per-pair shifts](particle-expressions.md).
All three pair-expression styles also support [screened nuclear
`zbl()` formulas](zbl-expressions.md), with explicit physical unit scaling.

Styles `zbl` and `zbl_mixture` provide the source switched collision law.
Both accept global `inner`, `cutoff`, `coulomb_constant` and `angstrom`;
uniform `zbl` accepts `z1,z2`, while mixture `coefficients` contain
`[type1,type2,z1,z2]`. Imported mixtures use `lammps_coefficients="zbl"`
and retain the supplied global cutoff. [Complete example, type mixing,
stable cutoff limits and molecular weight conventions](zbl.md).

Styles `gaussian_pair` and `gaussian_barrier` accept `amplitude,decay`
or `integral,center,width`, respectively, plus the ordinary radial
cutoff/shift/search settings. Style `gaussian_mixture` accepts `method`
(`well` or `barrier`), explicit coefficient rows and geometric/arithmetic/sixthpower
mixing. Imports use `lammps_coefficients="gauss"` or `"gauss/cut"` and
infer the matching method. [Complete examples, signed mixing, overlap
limits and occupancy](gaussian-pairs.md).

Styles `expanded_lj` and `expanded_lj_mixture` provide radial LJ size
shifts. Uniform fields are `epsilon,sigma,delta,core_cutoff`; actual
center cutoff is `core_cutoff+delta`. Mixture rows contain
`[type1,type2,epsilon,sigma,delta,core_cutoff]`. Imported coefficients
use `lammps_coefficients="lj/expand"` or `"lj/expand/coul/long"`, with
optional fallback core `cutoff`. The latter imports only the LJ rows;
add the charge kernel explicitly. [Complete examples, source offset
differences and charge composition](expanded-lj.md).

Styles `sphere_expanded_lj` and `sphere_expanded_lj_mixture` use actual
system radii. Uniform fields are `epsilon,sigma,core_cutoff`; mixture
rows are `[type1,type2,epsilon,sigma,core_cutoff]`. Imports use
`lammps_coefficients="lj/expand/sphere"` with optional core `cutoff`
fallback. [Complete example, current range, source sixth-power behavior,
energy offsets and growing-radius continuation](sphere-expanded-lj.md).

Style `reactive_polarization` nests `reactive` COMB/ReaxFF and `polarization`
induced-dipole specifications. Its joint `particles`, `total_charge`,
`tolerance` and `equilibrate_charges` options control the combined minimum.
The dipolar kernel requires `include_charge_charge=false`; the reactive
model retains its complete charge-charge energy. Nested coefficient files
are resolved relative to the run file and embedded for continuation.
[Units and supported functionals](reactive-polarization.md).

Style `heat_drive` accepts `rate` as a number or step expression, `every`,
Boolean `particle`, optional `particles`/`region`, `dimension`, `parameters`,
`max_atoms` and `max_operations`. Particle expressions also accept current
position, velocity, ID, type, mass and charge fields. Each event uses the
active timestep and retains the absolute protocol clock.
[HEX conventions, stage boundaries and example](heat-drive.md).

Style `berendsen_temperature` accepts `temperature` and positive `damping_time`,
with target ramp/expression, group/region and thermal-bias options shared
with `temperature_rescale`. Coupling uses the active timestep after each
completed step; target and region clocks remain absolute through protocols.
[Equations, finite-range guards and example](berendsen.md).

Style `temperature_rescale` accepts `temperature` as a number or step expression,
`every`, `window`, `fraction`, optional `final_temperature`/`ramp_steps`,
`start_step`, `particles`/`region`, `axes`, `remove_com`, `extra_dof`,
`boltzmann`, `parameters` and `max_atoms`. It scales thermal velocities after
completed steps and can preserve the selected mass-center drift.
[Target clocks, energy diagnostics and example](temperature-rescale.md).

Style `momentum_control` accepts positive integer `every`, three Boolean/integer
`linear` flags, Boolean `angular`/`rescale`, optional `particles`/`region`,
`eigen_tolerance` and `max_atoms`. It removes selected collective momentum
after completed absolute steps, with optional translational energy restoration.
The initial frame is retained; minimization and RATTLE combinations are rejected.
[Timing, source thermostat convention and example](momentum-control.md).

Style `one_way_gate` nests a `region` specification, with `direction`, positive
integer `every`, optional `particles` and `max_atoms`. It reverses wrong-sign
center velocity at the end of scheduled absolute steps. The initial frame
is retained before any gate action; moving poses are evaluated only when
needed. Native RATTLE and minimization combinations are rejected.
[Integration order, source conventions and example](one-way.md).

Style `flow_momentum_constraint` accepts three Boolean/integer `directions`,
optional `particles` and `max_atoms`. It cancels the selected group's net
force through a common acceleration, using only preceding models. The
ordered force sequence and cached phase remain embedded on continuation.
[Mass weighting, work, scope and example](flow-momentum.md).

Style `group_torque_drive` accepts three `torque` numbers or step expressions,
optional `particles`, named `parameters`, `eigen_tolerance` and `virial_mode`.
It acts through collective center forces using unwrapped orbital inertia,
with explicit singular projection and cached velocity-dependent force phase.
[Drive, pressure, response and example](group-torque.md).

Style `density_mode_bias` accepts a Cartesian `wavevector` or three integer
`modes` captured from the loaded initial cell, with `stiffness`, `target`,
optional `particles`, `coordinates` and `virial_mode`. The captured wavevector
stays fixed across pressure stages and restart. [Complex normalization,
coordinate branches and example](density-bias.md).

Region shape `breathing` nests a sphere/cylinder `region`, absolute `radius`
number or expression, optional named `parameters` and integer `start_step`.
It can be nested under `moving` and inside Boolean operations. MDR uses
`wall_dt` for the finite-difference radial surface velocity; conservative
walls report analytic shape work. [Scope and complete example](breathing-regions.md).

Region shapes `union` and `intersect` accept a `regions` array of at
least two distinct child region specifications and optional `side`.
Children may be primitive, open, moving or nested Boolean regions.
[Membership, exposed surfaces and motion work](boolean-regions.md).
MDR `region_walls` accept inside Boolean trees over supported primitive leaves,
including independently moving leaves with `wall_dt`. All potential faces
retain stable history slots. Boolean MDR walls require nonperiodic cells.
[Scope, serialized example and source conventions](mdr-boolean.md).

Style `charge_dynamics` nests a complete `model` charge-energy
specification, with positive fictitious `mass` or `mass_by_type`, optional
`particles` and selected `total_charge`. Top-level `charge_velocities`
sets initial rates; omitted rates are zero. Supplied charge phase is
constrained and propagated without an automatic equilibrium solve.
[Hamiltonian units and complete model choices](charge-dynamics.md).

Style `comb3` reads a third-generation COMB coefficient `file`, optional
`library_file` and explicit `type_elements`. Expanded `records`/`library`
also work. It supports fixed or variational charges, both conservative
Coulomb shift conventions, complete C/O/H libraries and embedded restart.
[COMB3 units, source differences and validation](comb3.md).

Style `scheduled_charges` nests a complete `model` and positive integer
`every` interval, with optional nonnegative `step_offset`. Charges relax
on the selected global steps and stay fixed between them. Protocol stages
retain the charge phase across changes of nuclear ensemble.
[Schedule, energy changes and supported parents](charge-schedule.md).

Styles `cvff_impropers`, `umbrella_impropers` and `fourier_impropers`
take typed `impropers` and matching `coefficients`, or explicitly selected
data-file topology/coefficient conventions. Native angles are radians.
[Improper geometry, integer flags and conservative limits](molecular-impropers.md).

Styles `distance_impropers` and `squared_distance_impropers` take typed
`impropers` and two parameters per coefficient type, or imported
`distance`/`sqdistharm` coefficients. Both retain the source first-atom
center; the squared-distance target is already squared.
[Atom-plane geometry, source ordering and units](distance-impropers.md).

Style `covalent_images` nests a supported SW/Tersoff `model`, including
file-backed mixtures and shifted/ZBL/MOD variants. `max_images` and
`max_sites` bound the explicit image enumeration. Each neighbor image
retains its own angular identity and contributes to primitive-cell work.
[Covalent image counting and continuation](covalent-images.md).

Style `rebo_images` nests an ordinary REBO `model`, with file-backed or
embedded coefficients. `max_images` and `max_sites` bound enumeration and
the complete three-hop image graph. Nested files resolve relative to the
run file; checkpoints embed all loaded coefficients.
[Reactive image counting and continuation](rebo-images.md).

Style `airebo_images` nests an `airebo`, `airebo_morse` or `airebo_bc`
`model`. Parent cutoff/energy flags and BC knots are preserved along with
`max_images` and `max_sites`. Nested files resolve and embed as above.
[Screened radial images, torsions and continuation](airebo-images.md).

Style `meam_images` nests a `meam`, `meam_ms` or `meam_spline` `model`.
It retains complete screening/radial images and primary embedding densities.
`max_images` and `max_sites` bound explicit enumeration; nested library,
parameter and spline coefficients are embedded after loading.
[Screening, angular density and continuation](meam-images.md).

Styles `cubic_lj` and `cubic_lj_mixture` use epsilon/sigma with derived
splice/cutoff radii. Mixture rows are `[i,j,epsilon,sigma]`, with ordinary
source LJ mixing. Imported systems accept `lammps_coefficients="lj/cubic"`;
independent cutoff parameters are rejected.
[Cubic continuation, stable limits and restart](cubic-lj.md).

Styles `cosine_squared_pair` and `cosine_squared_mixture` use epsilon,
sigma, cutoff and boolean `wca`. Mixture rows are
`[i,j,epsilon,sigma,cutoff,wca]`; all pairs must be explicit. Imported
systems accept `lammps_coefficients="cosine/squared"` and optional global
cutoff fallback. A source trailing `wca` becomes a native boolean.
[Adhesion, pure-WCA limits and continuation](cosine-pair.md).

Style `dreiding_hydrogen_bonds` takes permanent `bonds`, directed
`coefficients`, and `method="lj"` or `"morse"`. Native angle parameters
are radians. Imported systems can select `topology="system"` or selected
bond types; directed hydrogen-bond coefficients remain explicit.
[Donor roles, offsets, source audits and continuation](dreiding-hbond.md).

Style `charmm_coulomb` takes `inner`, `cutoff`, `dielectric` and boolean
`implicit`. Compose it with `charmm_lj` and ordinary or implicit CHARMM
torsions. `charmm_implicit_dihedrals` accepts the ordinary typed topology
and `lammps_coefficients="charmm"`; source pair rows may use the explicit
or implicit `lj/charmm/coul/charmm` names. Charge switching stays explicit
in its separate kernel entry. [Conservative charge energies and imports](charmm-coulomb.md).

## Staged simulation protocols

A run file can contain a nonempty `stages` array instead of top-level `steps`,
`minimize`, `thermostat`, `nvt`, or `npt`. Keep the initial state, periodic box,
interactions and optional default `dt` at the top level. Each stage needs a
unique nonempty `name`, plus dynamics `steps` or `minimize` settings. A dynamics
stage can override `dt` and choose its own temperature/pressure control; a
stage without a thermostat runs NVE. A minimization stage has zero dynamics
steps and no thermostat.

```json
"stages": [
  {"name": "relax", "minimize": {"ftol": 0.00001}},
  {"name": "heat", "steps": 1000,
   "nvt": {"temperature": 0.8, "final_temperature": 1.3,
           "ramp_steps": 1000, "tdamp": 0.12}},
  {"name": "equilibrate", "steps": 1000,
   "npt": {"temperature": 1.3, "pressure": 2.0, "tdamp": 0.12,
           "pdamp": 0.75, "tchain": 3, "pchain": 3}},
  {"name": "production", "steps": 1000}
]
```

Run [the complete liquid example](../examples/liquid-protocol.json), save
partway through heating, then finish its remaining 250 dynamics steps:

```sh
matterweave --input examples/liquid-protocol.json --steps 50 \
  --temperature --pressure --checkpoint protocol.npz > first.csv
matterweave --resume protocol.npz --steps 250 \
  --temperature --pressure > rest.csv
```

CSV output includes `stage` and `stage_step`, and always includes volume and
density for a protocol. Boundary steps appear once for each adjacent stage;
retain them to see the stage change. When combining restart logs, remove only
the repeated saved frame from the start of the resumed log. All ramp targets
use stage-local time and preserve it across restarts. Chain and piston rates
reset at a new stage; they continue unchanged when restarting inside a stage.

The `--steps` option limits total dynamics steps, not output rows or minimizer
iterations. A final checkpoint always contains the last emitted frame,
including any stage transition at that step. `--dt` overrides are not accepted
for protocols; set the timestep in the relevant stage instead.

For a cooperative stop, pass `--stop-file PATH` and create that file from
another process. The CLI stops after a completed frame and writes its final
checkpoint. The stop path must be separate from every input and output path.
This mechanism is also used by the browser workbench.

System format `lammps_binary_dump` imports a selected binary custom frame.
Options include `frame`, `columns`, `endian`, `bigint_bytes`, `mass_by_type`,
`orientation_frame` and bounded record limits. Revision-two files carry
column names; legacy files require explicit layout metadata.
[Formats, units and source-free continuation](binary-dump.md).

Trajectory option `--dump-format binary` selects full-precision custom
binary output. It follows text-dump initial/scheduled/final cadence and
embeds current masses, charges, forces and finite-particle fields.
[Format, metadata and example](binary-export.md).

Minimization `method="quickmin"` enables damped artificial dynamics. Its
`dt` belongs inside `minimize` and is independent of subsequent MD `dt`.
Existing `dmax`, `amax`, `rotation_scale`, force norms and budgets apply.
[Explicit Euler order, geometry, phase and example](quickmin.md).

Minimization `method="fire"` accepts nested `fire` controls, including
`integrator`, `abcfire`, adaptation factors and delay settings. Its initial
`dt` is an independent minimizer timestep. All controls remain embedded in
protocol checkpoints. [Adaptive algorithm and conventions](fire.md).

Minimization `method="hftn"` uses force differences and an inner conjugate
gradient solve in a bounded trust region. It uses the existing convergence,
geometric and evaluation limits. [Newton conventions and example](hftn.md).

Use `--dump-format extxyz` for full-precision extended XYZ output. Native
shape, spin and charge-velocity columns round-trip through the existing
`system.format="extxyz"` importer. Coordinate imports start fresh dynamics;
complete ensemble continuation uses checkpoints. [Format and example](extxyz-export.md).

Use `--dump-format xyz` for plain label/x/y/z trajectories. The shared
`--dump-elements NAME ...` option supplies names for types 1,2,... in
XYZ or extended XYZ output. [Plain XYZ and streaming input](xyz-export.md).

Native `recenter` models translate coordinates after drift and before the
next force evaluation. Target components are numbers, null or initial;
initial targets are resolved from the loaded input state and embedded in
protocols/checkpoints. Box, explicit lattice spacing and current bounding-box
fraction units are supported. [Coordinate control and example](recenter.md).

PDB coordinate output uses --dump-format pdb with optional --dump-elements
for chemical names. Fixed owners and cell are required; coordinates use
three decimal places. [PDB fields, limits and import semantics](pdb-export.md).

Style self_propulsion accepts magnitude, mode velocity/dipole/quat, optional
particles, body direction, type dipoles, dipole_frame, speed_threshold,
virial_mode, region, max_atoms and step_offset. The model embeds all inputs
for exact continuation. [Equations, modes and phase](self-propulsion.md).

Style self_alignment accepts magnitude, mode quat/dipole, optional particles,
body direction, type dipoles, dipole_frame, region, max_atoms and step_offset.
Selected owners must be finite particles. [Torque, power and phase](self-alignment.md).

The integrator object uses style brownian with temperature, positive friction,
positive seed, distribution uniform/gaussian/none, optional particles, boolean
axes and max_atoms. Stage overrides carry the random phase for a retained seed
and explicitly reseed for a changed seed. integrator:null disables it.
[Brownian equations, diagnostic velocities and continuation](brownian.md).

The integrator style brownian_body adds required rotational_friction, optional
rotational_temperature and rotation_axes to the point Brownian settings.
friction and rotational_friction accept positive scalars or body-axis triples.
Semiaxes/quaternions are required; mixed zero-semiaxis points use lab-axis
translation only. [Body updates and diagnostic conventions](brownian-body.md).

The integrator style brownian_sphere uses isotropic friction and
rotational_friction with equal positive selected semiaxes. It adds director,
rotation_style (geometric or projection) and planar_rotation. Both noises
use laboratory axes. [Director conventions and phase](brownian-sphere.md).

The potential style canonical_velocity_rescale requires temperature,
damping_time and a positive seed. It shares rescaling selections, COM bias,
axis masks, regions and target ramps/expressions. Random draws use the
absolute completed step. [CSVR law and diagnostics](canonical-rescale.md).

System format gro accepts frame, mass_by_name, type_by_name, length_scale,
velocity_scale, periodic and bounded max_atoms/max_bytes. --dump-format gro
exports default three-decimal centers and four-decimal velocities;
--dump-elements supplies type names. [GRO conventions and example](gro.md).

The potential style csld_temperature uses the canonical rescaling target,
damping_time, seed, selections, bias and clock fields, with normalized
Gaussian velocity mixing that can heat zero initial motion.
[CSLD finite-step conventions and source audits](csld.md).

Integrator style ffl requires temperature, damping_time and seed. It accepts
flip (rescale/no_flip/hard/soft), selected particle rows, target ramps or
expressions, start_step, step_offset and max_atoms. NumPy is selected
automatically. [Fast-forward order, heat and continuation](fast-forward-langevin.md).

Integrator style gle requires a square drift matrix, temperature and seed.
Optional covariance supplies a fixed stationary covariance; every sets the
bath stride. Selected rows, explicit initial_auxiliary, canonical target
ramps/expressions, clocks and resource bounds are portable. NumPy is selected
automatically. [GLE matrix units, initialization, heat and restart](generalized-langevin.md).

Integrator style baoab requires temperature, damping_time and seed. The
boolean zero removes net random momentum using selected masses. It supports
selected rows, target ramps/expressions, clocks and max_atoms. NumPy is selected
automatically. [BAOAB order, current-step target and heat](baoab.md).

Integrator style gjf requires temperature, damping_time and seed. method
selects one through eight; velocity selects vhalf (default) or vfull. Method
seven requires c2 and an explicit derived dt. Selections, target ramps and
expressions, clocks and max_atoms are portable. NumPy is selected automatically.
[GJF coefficients, velocity phase and timestep conventions](gjf.md).

Integrator style isokinetic accepts optional max_atoms and captures the positive
initial nuclear kinetic energy for all owners. It does not accept a temperature
or particle selection. NumPy is selected automatically.
[Gaussian isokinetic flow, target and continuation](isokinetic.md).

Integrator styles force_free and displacement_limited accept selected particle
rows and max_atoms. The limited variant requires nonnegative max_displacement
and retains its per-half-kick reset count across continued stages/checkpoints.
NumPy is selected automatically. [Verlet controls and source counter conventions](verlet-controls.md).

Integrator style prony_langevin requires temperature, weight/timescale terms
and seed. It accepts frozen or explicit initial_auxiliary, zero projection,
distribution uniform/gaussian, selected rows, target ramps/expressions, clocks
and resource bounds. NumPy is selected automatically.
[Prony memory, uniform source default and continuation](prony-langevin.md).

Fixed-cell point sampling also supports integrator style tfmc with positive
delta, temperature and seed. NumPy is selected automatically. Each step is a
Monte Carlo iteration; stored velocities are retained and dt does not set a
physical sampling time. See [tfMC settings and continuation](tfmc.md).

Styles zero_bonds, zero_angles, zero_dihedrals and zero_impropers retain typed
topology with zero bonded forces. System imports accept lammps_coefficients
zero or zero/nocoeff, including type-only coefficient rows and bond/angle
reference conversion. Zero bonds participate in top-level special_bonds
connection graphs. See [zero topology conventions](zero-bonded.md).

Style zero_pair retains cutoff, optional type-pair coefficients, mix and
full neighbor-list settings with zero pair forces. System coefficient imports
accept zero and zero/nocoeff, including type-only Pair/PairIJ rows. Top-level
special_bonds supplies both observation weight channels. See
[zero pair settings](zero-pair.md).

Styles reciprocal_ewald and reciprocal_pppm evaluate reciprocal, self,
background and optional slab terms without real-space Coulomb forces. They
use explicit splitting/resolution settings and preserve all parameters in
checkpoints. These are partial electrostatic models; see
[reciprocal-only conventions](reciprocal-only.md).

Styles reciprocal_dipole_ewald and reciprocal_dipole_pppm evaluate partial
reciprocal charge/dipole terms with body moments, forces and torques. Inputs
include finite semiaxes, orientations and explicit moment mappings. All
settings and body phase are checkpointed; see
[reciprocal multipole conventions](reciprocal-dipoles.md).

Styles ewald_real and dipole_ewald_real evaluate screened real-space partial
energies with cutoff, alpha, dielectric and optional Coulomb exclusion weights.
The dipolar style needs finite body geometry and moment mappings. They add no
reciprocal, self, background or slab energy; see
[real-space input and limits](ewald-real.md).

The periodic_images wrapper accepts ewald_real and dipole_ewald_real for
primitive-cell screened sums, including self images. Finite image exclusions
use image_special_bonds with explicit translated bonds; ordinary special_bonds
is rejected. See [screened image input](ewald-real-images.md).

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

[Berendsen pressure coupling](berendsen-pressure.md) uses potential style
berendsen_pressure for selected/coupled cell relaxation, partial dilation
and exact cached-force continuation with supported NVE/NVT/Langevin dynamics.

[Prescribed cell deformation](cell-deformation.md) uses style cell_deformation
for constant axial/tilt velocity or true rates, optional group coordinate
remapping and exact cached continuation across changing geometry and dt.

[Engineering deformation](engineering-deformation.md) adds erate components
with explicit or initially captured reference_lengths. The resolved reference
is embedded in protocols/checkpoints; target-cell helpers configure constant
rates for an explicit caller-controlled duration.

[Volume-preserving deformation](volume-deformation.md) adds volume_axes
for one or two free dimensions, with initially captured reference lengths
and aspect ratio, supported baths and complete physical continuation.

[Periodic cell oscillation](cell-oscillation.md) adds the cell_oscillation
style with axial/tilt amplitude-period rows, captured reference geometry,
optional volume_axes and an explicit start_step/step_offset phase clock.

[Polynomial cell targets](cell-polynomial.md) add the cell_polynomial style
with axial/tilt coefficient rows, captured reference geometry, optional
volume_axes and the same explicit step-based clock.

[Piecewise linear schedules](cell-schedule.md) add the cell_schedule style
with common times, axial/tilt displacement rows, captured reference geometry
and optional volume_axes. Final target geometry is held after the last time.

[Constant velocity-gradient flow](cell-flow.md) adds the cell_flow style with
three axial_rates and three shear_rates, exact coupled exponential evolution
over each executed timestep, and the same x/none coordinate remapping.

[Flow temperature helpers](flow-thermal.md) use a prepared State and CellFlow
model to sample streaming, observe thermal motion and rescale selected thermal
velocities. They do not add a potential style or install a thermostat.

[Flow-aware temperature control](flow-temperature-control.md) adds the
flow_temperature_control style with embedded control and flow specifications,
optional wrapped/origin choices, and a saved absolute-step offset.

[Flow-aware stochastic control](flow-stochastic-temperature.md) extends
flow_temperature_control to embedded CanonicalVelocityRescale and
CSLDTemperature models, including projected thermal noise and random restart.

[Constant-force group pulling](group-pull.md) adds mass-center tether and
equal-and-opposite coupled forces, optional fixed directions and complete
conservative cell work, with run-file and checkpoint support.

[Soft-core Lennard-Jones interactions](softcore-lj.md) provide Beutler
activation, analytic activation derivatives, finite overlap limits, typed
pairs, complete periodic images and exact continuation.

[Soft-core Coulomb interactions](softcore-coulomb.md) add Beutler charged
kernels, analytic activation derivatives, separate Coulomb weights, finite
charge/core limits, typed images and complete continuation.

[Soft-core class-2 Lennard-Jones interactions](softcore-class2.md) add Beutler
9-6 activation, conservative forces and activation derivatives, stable
stationary-point limits, typed images and complete continuation.

[Charge-dependent Gapsys Coulomb smoothing](gapsys-coulomb.md) adds quadratic
charged cores, smooth radial transitions, analytic activation derivatives,
explicit cutoffs, typed images and complete continuation.

[Gapsys Lennard-Jones smoothing](gapsys-lj.md) adds quadratic
12-6 and class-2 9-6 cores, analytic activation derivatives, explicit
cutoffs, typed images and complete continuation. Run-file styles are
`gapsys_lj` and `gapsys_class2`.

[Soft-core Morse interactions](softcore-morse.md) add two-branch
activation, finite zero-force cores, analytic activation derivatives, typed
images and complete continuation. Run-file style is `softcore_morse`.

[Energy perturbations and free-energy averaging](free-energy.md) add
immutable fixed-coordinate pair/charge comparisons, logarithmic Boltzmann
factors and stable weighted exponential averages.

[Free-energy analysis helpers](free-energy-estimators.md) add count-corrected
Bennett estimation, staged exponential averages, explicit-grid thermodynamic
integration and finite-difference integration.

[Multistate energies and MBAR estimation](multistate.md) add immutable
absolute or centered reduced-potential vectors, explicit physical charge
grids and a bounded native self-consistent free-energy solver.

[Test-area perturbations](test-area.md) add immutable volume-preserving
lattice-face changes, fresh geometric energy evaluation, logarithmic
observations and explicit interfacial-tension normalization.

[MBAR vector files](mbar-files.md) add bounded source-compatible score
streams, full-precision exclusive output and solver-ready pooling that retains
unequal sample counts.

[Screened soft-core Coulomb real-space interactions](softcore-ewald-real.md)
add Beutler Ewald kernels, molecular corrections, activation derivatives,
explicit reciprocal composition, typed images and complete continuation.

[CHARMM energy-switched soft-core LJ](softcore-charmm.md) adds a
smooth Beutler pair term, activation derivatives, explicit typed and image
models, and complete continuation. Existing CHARMM dihedral 1-4 terms remain
independent of pair activation.

[Soft-core and reciprocal TIP4P charges](softcore-tip4p.md) extend
implicit charge-site projection to Beutler/Gapsys kernels, screened real
components, separate reciprocal sums and complete charge-only typed tables.

[Absolute-step activation schedules](activation-schedule.md) add saved
piecewise linear paths, held and delayed updates, explicit typed/image/TIP4P
composition, and exact physical continuation across protocol stages.
