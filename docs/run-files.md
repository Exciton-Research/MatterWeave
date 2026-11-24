# Running a simulation from a file

A run file describes the initial state, interactions, and integration time
in reduced units. Supply its path to `matterweave --input FILE`. The module
entry point `python3 -m matterweave` accepts the same options. Start with the
[periodic pair input](../examples/periodic-pair.json).

| JSON field | Meaning |
| --- | --- |
| `version` | Required integer, currently 1. |
| `positions` | Required nonempty array of unwrapped Cartesian vectors, one per particle. |
| `potentials` | Required object containing the interactions below. An empty object gives free motion. |
| `box` | Three positive lengths for a periodic orthorhombic box with origin at zero. Omit for open boundaries on the Python backend. |
| `velocities` | One Cartesian velocity per particle. Defaults to zero. |
| `masses` | Positive scalar shared by all particles, or one positive mass per particle. Defaults to 1. |
| `types` | One positive integer particle type per row. Defaults to type 1 for all particles. |
| `dt`, `steps` | Positive timestep and nonnegative integer step count. Defaults are 0.002 and 20. Command-line values override these fields for the current run. |
| `special_bonds` | Optional nonbonded weights for pairs connected by one, two, or three bonds. |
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
or tabulated pair model. For example, the following replaces the entire
`potentials` object with a short-range repulsive interaction.

```json
{"tabulated_pair": {"radii": [0.25, 0.5, 1, 1.5, 2],
                    "energies": [3.0625, 2.25, 1, 0.25, 0],
                    "forces": [3.5, 3, 2, 1, 0]}}
```

The entries sample `U = (2-r)^2` and `F = 2(2-r)`. Supply more samples
where your model varies rapidly. [Force and interpolation conventions](reference.md)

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

The bond list in `potentials.bonds.bonds` supplies the connections. To add
connections without adding spring forces, supply their zero-based row pairs
in `special_bonds.bonds`. Include each connection once across both lists.
The weights apply to Lennard-Jones, LJ mixtures, and tabulated pair forces.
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

Use `matterweave --input run.json --backend numpy --temperature` to append
the measured whole-system temperature to the CSV. It includes all 3N
translational degrees of freedom and fluctuates even at equilibrium.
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
by volume). Dump bounds follow the box at each saved step. The final row of
the first CSV and the initial row of the continuation describe the same state.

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
velocities and conservative virial.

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
digits. Particle row 0 is dump ID 1. The bounds are periodic in all three
directions. These columns and bounds follow the LAMMPS native text format.
[LAMMPS dump manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/dump.rst)
and [custom dump writer](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/dump_custom.cpp)

For restart, use the NumPy checkpoint. It stores masses, types, interactions,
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

```json
"nvt": {"temperature": 0.8, "tdamp": 0.12, "tchain": 3,
        "final_temperature": 1.3, "ramp_steps": 1000}
```

For NPT, add `tchain`, `pchain`, `tloop`, or `ploop` to the existing `npt`
object. Their defaults are 1 to preserve existing simulations. Every chain
length and substep count must be a positive integer. Checkpoints retain all
chain rates and accelerations. [Numerical conventions](reference.md#nose-hoover-chains-and-fixed-volume-nvt)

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
