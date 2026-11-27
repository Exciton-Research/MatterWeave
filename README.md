# MatterWeave

MatterWeave is an extensible, pure-Python molecular dynamics engine for
classical particle systems. A particle can represent an atom or a coarse-grained
bead. Combine pair, electrostatic, bonded, metal and covalent interactions,
run bonded forces alone, or supply
[your own position-dependent forces](docs/custom-potential.md). Systems can have open boundaries
or orthorhombic/triclinic cells with independently periodic directions.

Native models now include Coulomb/DSF, direct Ewald and FFT PPPM electrostatics,
heterogeneous molecular topology, fixed-distance RATTLE constraints, EAM
alloy/FS metals, conventional, multi-state and spline MEAM, Stillinger-Weber/Tersoff
covalent materials and mixtures, and reactive C/H REBO and AIREBO interactions,
including AIREBO-M and bond-centric fits. Native [ReaxFF](docs/reaxff.md)
adds general reactive force fields with bond-order corrections, coordination,
angles, conjugation, torsion, hydrogen bonds and self-consistent QEq or
[ACKS2 charges](docs/acks2.md), including neutral fragment dissociation.
[QTPIE and relative-potential QEq](docs/overlap-charges.md) add Gaussian
overlaps, uniform relative fields and complete conservative energy derivatives.
[Streitz-Mintmire and Slater charge models](docs/streitz.md) add ionic
Slater-density electrostatics and composition with fitted EAM potentials.
Native [CTIP](docs/ctip.md) adds shielded ionic electrostatics, smooth
second-derivative cutoffs and self-consistent soft charge-bound penalties.
Permanent body dipoles support truncated and [periodic Ewald](docs/dipole-ewald.md)
forces, torques and pressure work, including mixed charge-dipole interactions.
These models run within MatterWeave, with no LAMMPS runtime dependency.
Pressure control supports [selected and coupled box lengths](docs/axis-pressure.md),
including partly periodic point, sphere and ellipsoid simulations.
[Analytic planar walls](docs/planar-walls.md) provide LJ, harmonic, Morse
and integrated colloid confinement with explicit force/work conventions.
[Tabulated walls](docs/tabulated-walls.md) accept custom energy/force
tables, with conservative cubic interpolation and embedded restart data.
[Expression and outside-only walls](docs/expression-walls.md) support
custom formulas with analytic derivatives and harmonic exterior restraints.
[Geometric region walls](docs/region-walls.md) provide spherical cavities,
cylinders, blocks and arbitrary planes with native analytic or user wall laws.
[Cones, tilted prisms and ellipsoids](docs/region-shapes.md) add exact
closest-point geometry, cap/apex contacts and complete force/work derivatives.
[Open containers](docs/open-regions.md) remove selected faces, permit
passage and offer reference or additive bounded-face contact laws.
[Moving regions](docs/moving-regions.md) add rigid translation, rotation,
step-driven expressions and an explicit actuator-work derivative.
[Hard reflection](docs/reflection.md) supports selected centers, all Cartesian
faces and multiple paired-wall crossings across scalar and array dynamics.
[Thermal scattering](docs/thermal-walls.md) adds diffuse, Maxwell and CLL
velocity distributions, tangential conveyors and exact random continuation.
[Rotational contact resistance](docs/granular-resistance.md) adds modular
sliding, rolling and twisting springs, friction and embedded contact memory.
[Material and adhesive contacts](docs/material-contacts.md) derive Hertz/DMT
forces from elastic properties and support restitution-controlled damping.
[JKR adhesion](docs/jkr-contacts.md) retains tensile bridges through geometric
separation, with native pull-off, contact memory and exact continuation.
[Multiple periodic images](docs/periodic-images.md) support small repeating
cells and self-image pressure for the supported finite-cutoff pair models.
[Charge and dipole image sums](docs/longrange-images.md) extend native Ewald,
PPPM and polar interactions to primitive cells, including self-image torque.
[Molecular image exclusions](docs/image-exclusions.md) subtract one bare
intramolecular pair while retaining interactions with periodic copies.
[Implemented coverage, numerical conventions, validation, and remaining gaps](docs/native-coverage.md)

Import existing point-particle LAMMPS data files, including charges, masses,
triclinic image flags and typed molecular topology, through the native reader.
[System import and unit conversion](docs/system-import.md) and
[mesh electrostatics, convergence and timings](docs/mesh-electrostatics.md)

Native CHARMM energy-switched LJ, Urey-Bradley angles, weighted 1-4 terms
and typed impropers support the imported 2004-atom solvated peptide case.
Batched molecular constraints accelerate the 1500-molecule water case while
preserving its completed state and diagnostic values exactly.
[CHARMM conventions](docs/charmm.md) and [validation and timings](benchmarks/results/constraints-and-charmm/README.md)

Use a [Langevin thermostat](docs/reference.md#langevin-dynamics) to equilibrate
a system, heat or cool it on a schedule, or couple selected particles to a
solvent bath. Both single-node engines support these runs.

To equilibrate a fluid at a specified pressure and temperature, run
`matterweave --input examples/npt-liquid.json --temperature --pressure` with
the NumPy extra installed. The periodic box changes volume and each output row
includes the mass density. [NPT run file](docs/run-files.md#constant-pressure-dynamics)
and [measurements against LAMMPS](docs/lammps-comparison.md#isotropic-npt)

For a multicomponent fluid, assign a type to each particle and set the
Lennard-Jones parameters for each species. Cross interactions can be specified
explicitly or generated with LAMMPS mixing rules.
[Two-species input](examples/lj-mixture.json) | [Run file format](docs/run-files.md#type-dependent-lennard-jones-interactions)

For molecular chains and rings, `special_bonds` scales nonbonded forces by
the number of connecting bonds. The folded-chain example excludes 1-2 and
1-3 interactions and applies half the LJ force between the end beads.
[Run file](examples/weighted-chain.json) and [comparison with LAMMPS](docs/lammps-comparison.md#special-bond-weights)

To relax a strained structure before dynamics, add a `minimize` block to the
run file. MatterWeave reports the final potential energy, force norm, and
stopping reason. [Relax a molecular chain](examples/relax-chain.json) and
[compare the minimized geometry with LAMMPS](docs/lammps-comparison.md#energy-minimization)

## Installation choices

The reference engine uses the Python standard library. NumPy, MPI and the
separate desktop GUI are optional; LAMMPS is needed only to reproduce external
comparisons. No simulation command installs packages automatically.
[Minimal, optional and offline installation](docs/installation.md)

Use [fixed-volume NVT](examples/nvt-liquid.json) with Nose-Hoover chains, or
run [a complete liquid protocol](examples/liquid-protocol.json) through
minimization, heating, NPT equilibration and NVE production. Protocol checkpoints
retain the current stage and its ramp progress.
[Run-file instructions](docs/run-files.md#staged-simulation-protocols)

## Run your own simulation

Install from this repository into an active Python environment. The installed
`matterweave` command reads a JSON run file and writes energies to standard
output. For a periodic system, it can also record a LAMMPS custom trajectory.

```sh
python3 -m pip install '.[arrays]'
matterweave --input examples/periodic-pair.json --backend numpy \
  --dump pair.lammpstrj --dump-every 10 --checkpoint pair.npz > energies.csv
matterweave --resume pair.npz --steps 100 --dump continuation.lammpstrj \
  --dump-every 10 > continuation.csv
```

For a charged molecule with typed bonds/angles, OPLS torsions, Ewald,
nonbonded exclusions and fixed-distance constraints, run
`matterweave --input examples/native-charged-chain.json --temperature --pressure`.
This is an illustrative reduced-unit model; supply a suitable parameter set
for the physical system being studied.

Use `python3 -m pip install .` and the default Python backend for a
standard-library installation. [Run file fields, particle numbering, and how
to replay a trajectory in LAMMPS](docs/run-files.md)

Add `--pressure` to record scalar pressure and all six pressure tensor
components for a periodic system. Python, NumPy, and MPI support the
measurement. [Pressure and stress conventions](docs/reference.md#pressure-and-stress)

## Run a bundled example

From the root of this repository, run the eight-particle chain for one step:

```sh
python3 -m matterweave chain --steps 1
```

```csv
step,potential,kinetic,total
0,-6.97513192054,3.52277244833,-3.45235947222
1,-6.97424850258,3.52188724815,-3.45236125442
```

Row 0 describes the initial configuration. Row 1 describes the system after one
timestep. Each energy is summed over the whole system in reduced units.
To record a longer run of the periodic 64-particle fluid:

```sh
python3 -m matterweave fluid --dt 0.002 --steps 100 > fluid.csv
```

Both examples start with seeded velocities. The default timestep is 0.002 and
the default run length is 20 steps. For use from other project directories,
install from the repository root into your active Python environment with
`python3 -m pip install .`.

For a chain that resists bending, run the periodic eight-bead zigzag.

```sh
python3 -m matterweave bent-chain --steps 100
```

Its seven springs hold neighboring beads together, and six angle terms pull
the initial 120-degree bends toward 110 degrees. Add `--backend numpy` to
use the array engine, or specify your own triplets with
[`HarmonicAngles`](docs/reference.md#harmonic-bond-angles).

To simulate four beads twisting about their middle bond, run

```sh
python3 -m matterweave torsion --steps 100
```

The example has three preferred twists per revolution. Both single-node
backends support it. [Specify Fourier dihedrals](docs/reference.md#proper-dihedrals)
or [reproduce the rotation and LAMMPS benchmarks](docs/torsion-benchmark.md).

## Run a larger periodic fluid

Install the optional NumPy backend and run a 48 by 48 by 48 lattice (110,592
particles) on one machine with four CPU workers:

```sh
python3 -m pip install '.[arrays]'
python3 -m matterweave fluid --backend numpy --side 48 --workers 4 --steps 10
```

The side length sets the number of sites per axis at fixed initial density.
The command streams total energies as CSV. For periodic and final saves during longer runs,
add `--checkpoint fluid.npz --checkpoint-every 50`. [Large-system runs and measurements](docs/large-systems.md)

For distributed-memory periodic fluids, install the MPI extra and launch
one process per slab. MPI checkpoints can resume with a different rank count
on a shared filesystem. [MPI setup, restart, and scaling measurements](docs/mpi.md)

## Comparison with LAMMPS

Across nine 100-step runs of two periodic fluids and a bonded-chain system,
all 99 sampled frames agreed within the benchmark tolerance of 1e-8 in
reduced units. The largest force-component difference was 1.70e-12, and the
largest total-energy difference per particle was 3.46e-14.

LAMMPS ran 11.8 to 13.9 times faster across six single-core timing cases on
an Intel Core i9-12900K. For the 110,592-particle fluid, MatterWeave ran at
6.69 steps/s and LAMMPS at 89.50 steps/s. MatterWeave computed frame energies
every step, while LAMMPS reported energies less frequently.
[Results by system, raw measurements, and reproduction instructions](docs/lammps-comparison.md)

For the binary fluid, all three mixing rules and an explicit cross interaction
gave a maximum force-component difference of 4.93e-12 from LAMMPS. On 4,096 particles with
explicit cross coefficients, median single-core throughput was 94.1 steps/s
for MatterWeave and 1,423 steps/s for LAMMPS.
[Binary-fluid accuracy, timings, and reproduction command](docs/lammps-comparison.md#binary-lennard-jones-fluid)

## MPI agreement and energy conservation

For a 512-particle fluid, trajectories on 1, 2, and 4 MPI ranks agreed with
NumPy to within 1.05e-12 per force component. Checks also covered interacting
pairs crossing slab and periodic boundaries and a restart from 2 to 4 ranks.
[MPI results](docs/mpi.md#trajectory-agreement-across-rank-counts)

Over 20 reduced time units in NumPy, halving the timestep from 0.002 to 0.001
reduced the peak total-energy change per particle from 1.45e-4 to 6.80e-5.
[Energy conservation results](docs/large-systems.md#energy-conservation-over-20-reduced-time-units)

## Working with the engine

Native [spline MEAM](docs/spline-meam.md) supports single/multicomponent
parameter files, angular density forces, minimization and exact restart.

Native [rotating spheres and granular contacts](docs/sphere-contacts.md)
support Hooke/Hertz forces, damping, friction, shear history, sphere system
import, spin output and exact damped restart.
Full-body sphere NVT and Langevin baths add rotational equilibration,
temperature ramps and exact continuation of thermostatted contact memory.
Sphere NPT also supports all four pressure modes, with fixed radii,
full-body thermostatting and exact restart of frictional contact histories.
[Planar walls and uniform fields](docs/walls-fields.md) add confinement,
gravity, conveyor shear and selected force loading.

Native [Class II molecular force fields](docs/class2.md) support 9-6 LJ,
anharmonic bonds/angles, every base class2 bonded cross term, charge coupling
and complete LAMMPS coefficient-section import.

Native [ellipsoids and Gay-Berne fluids](docs/ellipsoids.md) support analytic
forces/torques, reversible rigid-rotor integration, NVE/NVT/NPT, shape and
force-field import, orientation output and exact restart. Ellipsoid pressure
control includes independent lengths, tilts and applied stress, with full
translation/rotation thermostats and conservative shear work.
Fixed-cell Langevin dynamics also support rotational drag, thermal noise,
particle selection, temperature ramps and exact restart.
Native [dipolar rigid particles](docs/dipoles.md) add charge-dipole and
dipole-dipole interactions, uniform-field torques, full noncentral virials
and exact continuation with the existing body integrators.

Native [ADP metals and alloys](docs/angular-metals.md) support extended
setfl files, angular forces and exact restart.
[Independent-axis NPT](docs/anisotropic-pressure.md) supports separate
orthorhombic length dynamics, thermostat chains and ramps.
[Six-component NPT](docs/triclinic-pressure.md) also controls all three
cell tilts with symmetric shear integration and exact restart.
[Nonhydrostatic stress control](docs/stress-control.md) adds unequal normal
and nonzero shear loading, reference-cell work and optional reference resets.

Native [charge equilibration](docs/charge-equilibration.md) supports point
and shielded models with consistent energy, forces and charge output.
It works with minimization, dynamics, staged runs and exact restart.

Optional force-shifted LJ and conservative Hermite tables support smoother
energy-conserving dynamics. Constant-target NVT/NPT can report extended energy.
MPI fluids now support unequal masses, mixtures and reusable neighbor lists.
[Numerical conventions, measurements, and reproduction commands](docs/engine-validation.md)

- [Simulate a stretched bond](docs/first-simulation.md) and check your results against the motion of two masses connected by a spring.
- [Write a potential](docs/custom-potential.md) and check that its forces agree with the derivative of its energy.
- [Look up the public API and numerical conventions](docs/reference.md), including particle identity, periodic distances, units, and the cutoff convention.

The reference backend runs serially with Python 3.10+ and the standard
library. The NumPy backend supports periodic dynamics on a shared-memory CPU. Practical system size depends on interaction range, density, trajectory
length, and available time and memory. Lennard-Jones interactions use an automatic choice of direct or cell-list
neighbor search. Both methods support open and periodic systems. Run the
physics tests from the repository root with `python3 -m unittest discover -s tests -v`.
