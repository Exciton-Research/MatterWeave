# Comparison with LAMMPS

The benchmark starts MatterWeave's NumPy backend and an external LAMMPS
executable from identical float64 positions and velocities. It covers three
periodic systems in reduced Lennard-Jones units.

| System | Initial configuration | Interactions |
| --- | --- | --- |
| Fluid | Simple cubic lattice, spacing 1.3 | Lennard-Jones |
| Dense fluid | Face-centered cubic lattice, number density 0.8442 | Lennard-Jones |
| Chains | Simple cubic lattice, spacing 1.3, a chain along each row | Lennard-Jones and harmonic bonds |

Every particle has unit mass. Each coordinate starts with uniform jitter in
[-0.025, 0.025]. Initial velocities are Gaussian with standard deviation 0.8
before subtracting the center-of-mass velocity. Both engines use velocity
Verlet at timestep 0.002, unit epsilon and sigma, cutoff 2.5, skin 0.3, and
an energy shift at the cutoff. All pairs, including bonded neighbors, have
the full Lennard-Jones interaction. Each spring adds 15 times the squared
deviation from its rest length of 1.25.

## Short-trajectory accuracy

The comparison samples steps 0, 10, ..., 100 for seeds 42, 73, and 113.
Particles are matched by ID. Each entry below is the largest absolute
difference across all sampled frames and seeds for that system. Positions
are unwrapped. Position, velocity, and force differences are per Cartesian
component. Energy differences are per particle and include both pair and bond
contributions in the potential energy.

| System | Particles | Position | Velocity | Force | Potential energy | Kinetic energy | Total energy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fluid | 125 | 5.33e-15 | 4.05e-14 | 1.09e-12 | 5.00e-15 | 9.09e-16 | 5.46e-15 |
| Dense fluid | 256 | 4.44e-15 | 4.87e-14 | 9.66e-13 | 3.55e-14 | 9.99e-16 | 3.64e-14 |
| Chains | 216 | 8.88e-15 | 5.33e-14 | 1.70e-12 | 1.11e-14 | 6.58e-16 | 1.08e-14 |

All six quantities must stay below an absolute tolerance of 1e-8 for every
sample. The observations cover 100 steps of these specific initial states.
[Per-seed results](../benchmarks/results/lammps-cpu/accuracy.csv)

## Single-core throughput

Each measurement advances 60 steps after 10 warm-up steps using seed 42.
Both engines run on the same pinned logical CPU. MatterWeave uses one NumPy
worker and produces an in-memory frame with energies every step. LAMMPS uses
one MPI rank and reports its integration loop time with sparse thermodynamic
output. Both timers include neighbor-list rebuilds during integration and
exclude process startup, initialization, and trajectory dumps.

| System | Particles | MatterWeave steps/s | LAMMPS steps/s | LAMMPS speedup |
| --- | ---: | ---: | ---: | ---: |
| Fluid | 512 | 707.60 | 17,550.33 | 24.8x |
| Fluid | 4,096 | 99.77 | 2,162.70 | 21.7x |
| Fluid | 32,768 | 11.53 | 279.91 | 24.3x |
| Fluid | 110,592 | 3.83 | 89.49 | 23.3x |
| Dense fluid | 2,048 | 95.55 | 2,128.67 | 22.3x |
| Chains | 4,096 | 98.30 | 2,047.96 | 20.8x |

Rates use the median elapsed time of three runs per engine and case. At
110,592 particles the median 60-step loop took 15.65 seconds in MatterWeave
and 0.670 seconds in LAMMPS. [Individual timings](../benchmarks/results/lammps-cpu/timing.csv)

## Reproduce the measurements

These runs used an Intel Core i9-12900K (logical CPU 0), Python 3.14.4,
NumPy 2.5.5, and the LAMMPS wheel version 2025.7.22.4.0. Use a LAMMPS
executable built with the MOLECULE package for the bonded cases. From the
MatterWeave repository root on Linux, select a CPU in your allowed set and run

```sh
python3 -m pip install '.[arrays]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 \
    python3 -m benchmarks.lammps_compare --lmp /absolute/path/to/lmp \
    --out /tmp/matterweave-lammps-results
```
