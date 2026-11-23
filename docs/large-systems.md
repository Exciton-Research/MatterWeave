# Single-node simulations with NumPy

The array backend integrates a three-dimensional, single-species Lennard-Jones
system in a fixed rectangular periodic box. It uses float64 positions, velocities
and forces. CPU workers evaluate disjoint blocks of particles, accumulating
each particle's force locally. A Verlet neighbor list stores candidate indices
and rebuilds when a particle moves more than half the skin from its build
position. At fixed density and cutoff, the number of stored neighbors per
particle typically stays bounded as system size grows.

## Run a fixed-density benchmark

Install from the repository root with `python3 -m pip install '.[arrays]'`.
Use `--side 48` for 110,592 particles or `--side 100` for 1,000,000. The
lattice spacing is 1.3, the cutoff is 2.5, and the skin is 0.3 in reduced units.
Use the same side, timestep, and number of steps to compare worker counts.
On Linux, this command measures process wall time and peak resident memory:

```sh
/usr/bin/time -f 'elapsed_s=%e peak_rss_kib=%M' python3 -m matterweave fluid \
    --backend numpy --side 100 --workers 4 --steps 10
```

## Use your own initial state

```python
from matterweave import LennardJones
from matterweave.array_md import periodic_lj

frames = periodic_lj(
    positions=[(0.0, 0.0, 0.0), (1.2, 0.0, 0.0)],
    velocities=[(0.1, 0.0, 0.0), (-0.1, 0.0, 0.0)],
    box=(8.0, 8.0, 8.0),
    masses=[1.0, 2.0],
    model=LennardJones(epsilon=1.0, sigma=1.0, cutoff=2.5, skin=0.3),
    dt=0.002, steps=100, workers=2,
)
for frame in frames:
    if frame.step % 25 == 0:
        print(frame.step, frame.potential_energy + frame.kinetic_energy)
```

The iterator yields the initial frame and then one per completed timestep.
Rows retain their input order. Positions are unwrapped and frame arrays are
read-only. Consume frames as they arrive to keep trajectory storage bounded.
The backend supports scalar mass or one mass per particle. For a bead-spring model, pass a `HarmonicBonds` instance as
`bonds=` to `periodic_lj`. Its endpoints are zero-based particle rows. Springs
use minimum-image distances and each contributes once to energy. Bonded
neighbors also interact through the Lennard-Jones potential. To add bending,
pass `angles=HarmonicAngles(triplets, stiffness, theta0)` alongside `bonds=`.
Each triplet contains three row indices with the vertex in the middle.
The equilibrium angle is in radians. [Angle conventions](reference.md#harmonic-bond-angles)

For torsional forces, supply `dihedrals=FourierDihedrals(quartets, terms)`.
Quartets can share particles. [Fourier coefficients and signed angles](reference.md#proper-dihedrals)

The reference
backend additionally supports open boundaries and user-defined potentials. For distributed-memory periodic fluids see the [MPI backend](mpi.md).

## Checkpoint and restart

To save every 50 steps and again at the end of the run, then advance another
100 steps from the saved state:

```sh
python3 -m matterweave fluid --backend numpy --side 48 --workers 4 --steps 200 \
    --checkpoint fluid.npz --checkpoint-every 50
python3 -m matterweave --resume fluid.npz --workers 4 --steps 100 \
    --checkpoint fluid.npz --checkpoint-every 50
```

The first CSV row on resume is the saved step (200 in this example).
The final row is step 300. Keep just one copy of the boundary row when
combining logs. Each file contains full-precision unwrapped positions,
velocities, masses, box, completed step, timestep, Lennard-Jones settings,
and any bond, angle or dihedral topology and coefficients. The writer flushes a temporary
file in the destination directory and atomically replaces the previous file.
A resumed run reconstructs the neighbor list and forces from the saved positions.
Use the same worker count and numerical environment for exact comparisons of
reported energies. Changing the worker count can change reduction roundoff.

To save a frame from a custom array simulation, call
`matterweave.checkpoint.save_checkpoint(path, frame)`. Continue with
`matterweave.checkpoint.restart(path, steps=100, workers=4)`, which returns
the same frame iterator as `periodic_lj`. Runs with dihedrals write version 3,
including the quartets and all Fourier coefficients. Of the remaining runs,
those with angles write version 2 and those with just pair or bond forces
write version 1. The reader supports all three versions. They use NumPy's
NPZ container with numeric arrays and JSON settings and can be read with
`numpy.load(path, allow_pickle=False)`.

## Measured runs

On an Intel Core i9-12900K with Python 3.14.4 and NumPy 2.5.5, one run at
each size gave the following results. Times include startup, initialization,
neighbor-list construction, and 10 integration steps with four worker threads.

| Particles | Wall time | Peak resident memory |
| ---: | ---: | ---: |
| 110,592 | 1.12 s | 143 MiB |
| 1,000,000 | 8.93 s | 876 MiB |

These short runs exercise capacity and throughput for this specific fluid.
To assess a production trajectory, measure at the intended density, timestep,
cutoff, and output frequency over enough steps to include repeated neighbor
rebuilds. For a numerical check, the test suite compares small periodic
trajectories with the direct all-pairs engine, including unequal masses,
periodic crossings, and Verlet rebuilds.

### Sustained throughput and restart

From the repository root, run `python3 -m benchmarks.restart --workers 1`
and repeat with `--workers 4`. The benchmark uses 110,592 particles, timestep
0.002, skin 0.3, and 200 steps with seeded Gaussian velocities. It times
integration after the initial force evaluation. Restart time includes loading
the checkpoint, rebuilding neighbors, and evaluating the saved frame's forces.
Peak resident memory covers the entire process, including restart and verification.

| CPU workers | Steps/s | Rebuilds after initialization | Peak memory | Restart time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.58 | 11 | 242.7 MiB | 1.557 s |
| 4 | 11.66 | 11 | 242.7 MiB | 0.531 s |

Both files measured 5,310,520 bytes. These are single measurements on the
machine described above. The benchmark checks restored forces against the
original frame before reporting results.

### Energy conservation over 20 reduced time units

Two single-worker NumPy runs started from the same 512-particle periodic fluid
(8 sites per axis, spacing 1.3, seed 42) with no thermostat. They used the
same initial state generator and energy-shifted Lennard-Jones model as the
[LAMMPS comparison](lammps-comparison.md). The initial total energy per
particle was -1.497266862453841 in reduced units.

| Timestep | Steps | Final time | Final energy change per particle | Largest absolute change per particle |
| ---: | ---: | ---: | ---: | ---: |
| 0.002 | 10,000 | 20 | -1.139e-4 | 1.453e-4 |
| 0.001 | 20,000 | 20 | -5.499e-5 | 6.801e-5 |

At each integration step, the benchmark subtracts the initial total energy
per particle from its current value. Halving the timestep reduced the largest
absolute change by a factor of 2.14 for this initial state and duration.
The CSV records the signed change and the largest absolute change so far at
intervals of 0.2 reduced time units. [Energy history](../benchmarks/results/periodic-fluid/energy.csv)

To reproduce the runs from the MatterWeave repository root with the NumPy
extra installed, run

```sh
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.energy_conservation > energy.csv
```
