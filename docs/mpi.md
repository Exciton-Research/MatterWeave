# Distributed periodic fluid

The MPI backend splits a rectangular periodic box into equal slabs along x.
Each rank integrates its owned particles using velocity Verlet and unit masses.
It migrates particles by global ID after the drift, exchanges a cutoff-wide
halo, and evaluates Lennard-Jones forces on local particles. Energies are summed
across ranks. The CLI initializes its own planes on each rank and generates the
same lattice and velocities for every rank count.

## Launch

Use an MPI installation with a matching launcher and mpi4py runtime on every
host, then install the package in the environment visible to all ranks.

```sh
python3 -m pip install '.[mpi]'
mpiexec -n 2 python3 -m matterweave.mpi_md --shape 32 32 32 --steps 30
```

Rank zero writes total energies as CSV. Each dimension sets the lattice site
count at spacing 1.3. The slab width must be at least the force cutoff (default
2.5), and each box length must be at least twice the cutoff. With two ranks
the same peer owns both neighboring slabs. A particle within reach of both
faces is sent once.

## Custom particle state

Call `matterweave.mpi_md.periodic_mpi(ids, positions, velocities, box, ...)`
on every rank, with only that rank's input particles. Supply a globally unique
signed 64-bit integer ID per particle and unwrapped float64 Cartesian coordinates
and velocities of shape (local particle count, 3). An empty input rank supplies
arrays of shape (0, 3). Initial ownership may be arbitrary. Each completed
frame returns rank-local IDs, positions, velocities and forces in corresponding
row order, plus global energies. Follow particles by ID across migrations.
All ranks must consume the generator in lockstep.

This first implementation performs cell search at every step, exchanges migration
packets through an all-to-all collective and exchanges halo coordinates only
with adjacent ranks. Communication and force computation run sequentially.
The supported model is single-species Lennard-Jones with zero skin, one unit
of mass per particle, and a fixed orthorhombic box. Bonded forces and NPZ
restart are available through the [single-node backend](large-systems.md).

## Checkpoint and restart across rank counts

Use a shared POSIX filesystem with the same path visible to every rank.
This example advances to step 200 on two ranks, then to step 300 on three:

```sh
mpiexec -n 2 python3 -m matterweave.mpi_md --shape 32 32 32 --steps 200 \
    --checkpoint fluid.mwmpi --checkpoint-every 50
mpiexec -n 3 python3 -m matterweave.mpi_md --resume fluid.mwmpi --steps 100 \
    --checkpoint fluid.mwmpi --checkpoint-every 50
```

The first row on restart repeats the saved step. Keep one copy when joining
CSV logs. The new slab widths must still accommodate the saved cutoff.

Every rank writes its owned particles into a separate range of one temporary
file. Each record contains a signed 64-bit ID, unwrapped position, and velocity
(56 bytes total). A version header and JSON metadata describe the run. Rank
zero publishes the file by atomic replacement after all writers flush and
report success. An aborted job can leave a hidden temporary file beside the
previous checkpoint. For a restart, ranks read balanced slices, redistribute
particles by position, and recompute halos, forces, and energies. Changes in
summation order across decompositions can produce roundoff differences.

For a custom run, call `matterweave.mpi_checkpoint.save_checkpoint(path, frame,
comm=comm)` on every participating rank at the same completed step. Continue
with `matterweave.mpi_checkpoint.restart(path, steps=100, comm=comm)`.

### Restart measurements

A 110,592-particle checkpoint occupied 6,193,410 bytes. One two-rank write
took 0.0020 s and a three-rank restart through the first force evaluation took
0.4319 s. Both measurements used one host and a memory-backed filesystem
(tmpfs). Disk and cluster filesystem timings require a run on those systems.
From the repository root, use a disposable file path to reproduce the benchmark:

```sh
mpiexec -n 2 python3 -m benchmarks.mpi_restart write bench.mwmpi
mpiexec -n 3 python3 -m benchmarks.mpi_restart read bench.mwmpi
```

## Verify and measure

From the repository root, run the trajectory checks under two and three ranks:

```sh
mpiexec -n 2 python3 -m mpi4py -m tests.mpi_fluid
mpiexec -n 3 python3 -m mpi4py -m tests.mpi_fluid
```

The small validation case gathers frames on rank zero for comparison to the
single-node engine. It checks ownership, IDs, short trajectories, forces,
energies, empty ranks and migration across both types of boundary. Ordinary
simulation gathers no global particle snapshots.

For strong scaling, hold the shape fixed and change rank count. For weak
scaling, grow the x dimension with rank count at fixed local density.

```sh
mpiexec -n 1 python3 -m matterweave.mpi_md --shape 32 32 32 --steps 30 --benchmark
mpiexec -n 2 python3 -m matterweave.mpi_md --shape 32 32 32 --steps 30 --benchmark
mpiexec -n 2 python3 -m matterweave.mpi_md --shape 64 32 32 --steps 30 --benchmark
```

The benchmark excludes initialization, reports the number of distinct hostnames,
and prints maximum per-rank resident memory on Linux. Communication time covers
migration, halo packing/exchange and reductions, including time waiting for
peers. Force time includes neighbor search. Each phase reports its own rank
maximum. On a cluster, request hosts from your scheduler and use its placement
options. Check the reported host count before interpreting network scaling.

Single-host results on an Intel Core i9-12900K with MPICH 5.0.2, mpi4py
4.1.2 and NumPy 2.5.5, one 30-step measurement per configuration:

| Particles | Ranks | Steps/s | Communication (s) | Forces (s) | Peak MiB/rank |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 1 | 2.739 | 0.032 | 10.912 | 71.5 |
| 32,768 | 2 | 5.228 | 0.103 | 5.705 | 69.9 |
| 65,536 | 2 | 2.740 | 0.124 | 10.877 | 75.5 |

These runs use MPI processes on one host. Inter-host network performance
requires a separate measurement with ranks placed on different machines.
