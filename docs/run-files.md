# Running a simulation from a file

A run file describes the initial state, interactions, and integration time
in reduced units. Supply its path to `matterweave --input FILE`. The module
entry point `python3 -m matterweave` accepts the same options. Start with the
[periodic pair input](../examples/periodic-pair.json).

| JSON field | Meaning |
| --- | --- |
| `version` | Required integer, currently 1. |
| `positions` | Required nonempty array of unwrapped Cartesian vectors, one per particle, unless imported through `system`. |
| `system` | Import a local LAMMPS data file, with optional atom style, boundary flags and mass overrides. [Import fields and coefficient conversion](system-import.md) |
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
| `constraints` | Optional RATTLE fixed-distance constraints for fixed-cell NVE/NVT. |
| `minimize` | Optional conjugate-gradient relaxation before dynamics. An empty object selects the defaults. |
| `thermostat` | Optional Langevin heat bath. |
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

Add `"constraints":{"bonds":[[0,1,1.0],[1,2,1.2]]}` at top level to hold
these two distances fixed. The integrator projects positions and velocities
and subtracts two constraint degrees of freedom from temperature. Fixed-cell
NVE and NumPy NVT support constraints; incompatible integration/minimization
combinations fail before simulation output opens.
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
finite pair or Ewald/PPPM/dipolar model. It sums every periodic real image, including
self-image energy and pressure, beyond the minimum-image cell-size limit.
Optional `max_images` bounds candidate translations per particle pair.
Wrapped Ewald/PPPM/DipoleEwald accept inner or inherited top-level
`special_bonds`, subtracting one nearest bare pair while retaining periodic
replicas. Finite image pairs still reject these selections; topology that
selects a periodic copy remains unsupported.
[Molecular correction and source conventions](image-exclusions.md).
[Supported pairs, counting, geometry and cost](periodic-images.md).
[Long-range corrections and self-dipole torque](longrange-images.md).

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
This mechanism is also used by the desktop GUI.
