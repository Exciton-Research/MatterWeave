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

Each of the three systems ran for 100 steps with seeds 42, 73, and 113. Sampling
steps 0, 10, ..., 100 gave 11 frames per run and 99 frames across nine runs.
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

All nine runs passed the absolute tolerance of 1e-8 for all six quantities.
The largest force-component difference, 1.70e-12, occurred in the chains
with seed 42. The largest total-energy difference per particle, 3.64e-14,
occurred in the dense fluid with seed 113. These values measure agreement
between engines at the same step. A separate longer NumPy run measures the
change from its own initial energy as the timestep varies.
[Energy conservation results](large-systems.md#energy-conservation-over-20-reduced-time-units)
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

The six cases each have three paired timings, for 18 comparisons. MatterWeave
ran first on repeats 1 and 3, and LAMMPS ran first on repeat 2. For each
engine, divide 60 steps by its median elapsed seconds to obtain steps/s.
The speedup is the MatterWeave median time divided by the LAMMPS median time.
LAMMPS ran 20.8 to 24.8 times faster across these cases. At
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

The [benchmark script](../benchmarks/lammps_compare.py) writes two files in
the output directory. A complete `accuracy.csv` contains nine data rows, one
per system and seed. Each row records the sample count and the six maximum
absolute differences. A complete `timing.csv` contains 18 data rows, one per
system size and repeat. The columns `mw_seconds` and `lmp_seconds` give
elapsed seconds for the recorded number of steps.

## Verification record

The benchmark script and raw measurements are recorded in MatterWeave commit
`0a5ab06`. All 19 MatterWeave unit tests passed in the measurement environment.
To repeat the unit checks from the MatterWeave repository root, run

```sh
python3 -m unittest discover -s tests -v
```

During verification, the separate `make -C src check` in the enclosing LAMMPS
source checkout stopped at its documentation check because Doxygen was
unavailable. All LAMMPS simulations used for the comparison completed.
