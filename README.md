# MatterWeave

MatterWeave is an extensible, pure-Python molecular dynamics engine for
classical particle systems. A particle can represent an atom or a coarse-grained
bead. Combine Lennard-Jones interactions, harmonic bonds, bond angles, and
periodic dihedrals, or supply a position-dependent potential for your model. Systems can have open boundaries
or a rectangular periodic cell.

## Run your first simulation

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
largest total-energy difference per particle was 3.64e-14.

LAMMPS ran 20.8 to 24.8 times faster across six single-core timing cases on
an Intel Core i9-12900K. For the 110,592-particle fluid, MatterWeave ran at
3.83 steps/s and LAMMPS at 89.49 steps/s. MatterWeave computed frame energies
every step, while LAMMPS reported energies less frequently.
[Results by system, raw measurements, and reproduction instructions](docs/lammps-comparison.md)

## MPI agreement and energy conservation

For a 512-particle fluid, trajectories on 1, 2, and 4 MPI ranks agreed with
NumPy to within 1.05e-12 per force component. Checks also covered interacting
pairs crossing slab and periodic boundaries and a restart from 2 to 4 ranks.
[MPI results](docs/mpi.md#trajectory-agreement-across-rank-counts)

Over 20 reduced time units in NumPy, halving the timestep from 0.002 to 0.001
reduced the peak total-energy change per particle from 1.45e-4 to 6.80e-5.
[Energy conservation results](docs/large-systems.md#energy-conservation-over-20-reduced-time-units)

## Working with the engine

- [Simulate a stretched bond](docs/first-simulation.md) and check your results against the motion of two masses connected by a spring.
- [Write a potential](docs/custom-potential.md) and check that its forces agree with the derivative of its energy.
- [Look up the public API and numerical conventions](docs/reference.md), including particle identity, periodic distances, units, and the cutoff convention.

The reference backend runs serially with Python 3.10+ and the standard
library. The NumPy backend supports periodic Lennard-Jones dynamics on a shared-memory CPU. Practical system size depends on interaction range, density, trajectory
length, and available time and memory. Lennard-Jones interactions use an automatic choice of direct or cell-list
neighbor search. Both methods support open and periodic systems. Run the
physics tests from the repository root with `python3 -m unittest discover -s tests -v`.
