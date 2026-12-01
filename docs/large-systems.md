# Single-node simulations with NumPy

The array backend integrates particles in a fixed cell, including triclinic
and partially periodic cells supplied as `Cell` objects. The optimized LJ neighbor
kernels and timings below apply to fully periodic orthorhombic boxes.
The separate [optional NumPy EAM path](eam-numpy.md) supports direct EAM
forces in additional geometries with its own cutoff and composition bounds.
Use `periodic_md` to select a pair model, run bonded terms alone, or add
[custom position-dependent forces](custom-potential.md#vectorized-forces-in-a-periodic-system).
The `periodic_lj` entry point supplies Lennard-Jones interactions by default.
Pass additional registered interactions through `potentials=`, charges through
`charges=`, and fixed-distance constraints through `constraints=`.
[Native model coverage and performance limits](native-coverage.md)
The backend uses float64 positions, velocities
and forces. With one worker, a half neighbor list stores each candidate pair
once. The worker adds the pair force to one particle and subtracts it from
the other. With multiple workers, each thread owns disjoint particle rows
and computes their forces independently. The Verlet list stores candidate indices
and rebuilds when a particle moves more than half the skin from its build
position. At fixed density and cutoff, the number of stored neighbors per
particle typically stays bounded as system size grows.

Only occupied bins consume storage. In very large boxes the engine widens
bins as needed to keep their indices representable. It still tests each
candidate's minimum-image distance against the same physical cutoff.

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
the same frame iterator as `periodic_md`. Tabulated, pair-free, and custom
force runs write version 4. It includes any table samples and custom
potential names. Lennard-Jones runs with built-in terms continue to write
versions 1 through 3 according to their bonded topology.
Thermostatted runs write version 5, including the last integration force
and the bath settings. A mixture model or any particle type other than 1 selects
version 6, which also stores the particle types and any mixture coefficients
and mixing rule. Versions 1 through 5 restore all particles as type 1.
Version 7 stores the special bond graph and its three LJ weights. Versions
1 through 6 restore full pair weights. Version 8 stores NPT settings, the
current cell, and all three thermostat and barostat rates so a simulation can
continue through a change in volume. NPT settings also retain final targets
and the absolute ramp duration when a schedule is supplied. Version 9 stores
custom integrator names and JSON state. Supply the matching
Python hooks on restart. [Custom integration](custom-integrator.md)

All versions use NumPy's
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

NVT and chained NPT checkpoints use version 10 to store the complete chain
state. Versions 1 through 9 remain readable.

Staged protocols use checkpoint version 11 to retain the stage index,
stage-local completed step and protocol specification.
[Protocol restart conventions](reference.md#sequential-protocols)

Force-shifted LJ and Hermite tables use version 12 to preserve their numerical
options. Runs with thermostat coordinates use version 13, also preserving
extended-energy continuity. Versions 1 through 11 remain readable. An old
thermostatted checkpoint restores its particle trajectory but starts its
extended-energy diagnostic at a fresh additive offset.

Native interactions, charges and triclinic/partial-periodic cells use version
14. Fixed-distance constraints use version 15. Their tables and coefficients
are self-contained in the checkpoint. [Coverage and conventions](native-coverage.md)

Nonfinite coordinates, velocities, energies, or forces are rejected before
a completed frame is returned or a checkpoint is replaced. Malformed
checkpoint metadata produces a readable error. Atomic replacement still
preserves the previous checkpoint if writing fails.

### Profile force and neighbor costs

Use `python3 -m benchmarks.profile_md --side 16 --steps 80 --workers 1
--repeats 3 --out /tmp/profile-md` for repeated timings plus a separate
`cProfile` run. Initialization and the first force calculation are excluded.
The output includes raw trial times, neighbor rebuild counts, Python/NumPy
versions and platform details, a sorted function report, and a profile file
that can be opened with Python's `pstats` module. Threaded native work is not
attributed to Python worker functions; use single-worker profiles to identify
kernel costs and unprofiled trials to compare throughput.

The profiler also writes `phases.csv`, with separate initialization,
integration, and CSV formatting/write measurements for fluids and bonded
chains. CSV uses a temporary local file; these timings do not measure a
cluster filesystem or trajectory dumps. [New measurements](engine-validation.md)

In a 4,096-particle, 80-step, single-worker test, gathering coordinate rows
with `numpy.take` increased median throughput from 188.95 to 225.55 steps/s
(19.4%). Both builds used Python 3.14.4, NumPy 2.5.5, timestep 0.002, cutoff
2.5, skin 0.3, the same seed and three timed trials. Neighbor lists rebuilt
three times in every trial. Across 972 separately checked frames, positions,
velocities, forces, energies and pressure tensors were identical before and
after the change, including multiple workers, mixtures, NVE and NPT. These
measurements describe this system and environment; they are not a general
speedup guarantee. [Raw before/after timings](../benchmarks/results/coordinate-gather/)
