# Comparison with LAMMPS

The benchmark starts MatterWeave's NumPy backend and an external LAMMPS
executable from identical float64 positions and velocities. The single-species
runs below use three periodic systems in reduced Lennard-Jones units.
The [binary-fluid comparison](#binary-lennard-jones-fluid) uses two masses and
type-dependent interactions.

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

The single-worker NumPy kernel follows the LAMMPS half-list convention.
Each pair strictly inside the cutoff contributes one shifted energy and
equal and opposite forces. MatterWeave assigns the pair to the smaller
particle row and processes neighbors in row order. For very close pairs it
can compute the radial force and multiply by the unit displacement when the
usual force multiplier overflows. The force at separation `1e-22` with unit
epsilon and sigma is about `4.8e287` in reduced units. At `1e-25` it
exceeds float64 range and the simulation raises an error.
[LAMMPS lj/cut manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj.rst),
[neighbor lists](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Developer_par_neigh.rst),
and [pair force implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_lj_cut.cpp)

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
| Dense fluid | 256 | 4.44e-15 | 4.87e-14 | 9.66e-13 | 3.46e-14 | 9.99e-16 | 3.46e-14 |
| Chains | 216 | 8.88e-15 | 5.33e-14 | 1.70e-12 | 1.11e-14 | 6.58e-16 | 1.08e-14 |

All nine runs passed the absolute tolerance of 1e-8 for all six quantities.
The largest force-component difference, 1.70e-12, occurred in the chains
with seed 42. The largest total-energy difference per particle, 3.46e-14,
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
| Fluid | 512 | 1,256.32 | 17,410.58 | 13.9x |
| Fluid | 4,096 | 175.82 | 2,175.21 | 12.4x |
| Fluid | 32,768 | 20.21 | 280.24 | 13.9x |
| Fluid | 110,592 | 6.69 | 89.50 | 13.4x |
| Dense fluid | 2,048 | 178.93 | 2,112.58 | 11.8x |
| Chains | 4,096 | 168.61 | 2,042.61 | 12.1x |

The six cases each have three paired timings, for 18 comparisons. MatterWeave
ran first on repeats 1 and 3, and LAMMPS ran first on repeat 2. For each
engine, divide 60 steps by its median elapsed seconds to obtain steps/s.
The speedup is the MatterWeave median time divided by the LAMMPS median time.
At 110,592 particles the median 60-step loop took 8.97 seconds in MatterWeave
and 0.670 seconds in LAMMPS. Across the six cases the half-list kernel ran
1.72 to 1.87 times faster than the previous single-worker measurements.
[Individual timings](../benchmarks/results/lammps-cpu/timing.csv)
and [previous timings](https://github.com/Exciton-Research/matterweave/blob/c97ce74/benchmarks/results/lammps-cpu/timing.csv)

## Binary Lennard-Jones fluid

The accuracy check starts 108 particles of each species in a periodic box.
The masses are 1 and 2. Both engines use shifted LJ energies, a neighbor
skin of 0.3, and 100 NVE steps at timestep 0.002. Three runs exercise the
geometric, arithmetic, and sixthpower mixing rules. A fourth sets the cross
interaction explicitly to epsilon 0.42, sigma 1.06, and cutoff 2.8. This
cutoff extends beyond both like-pair cutoffs (2.3 and 2.5).

Each LAMMPS trajectory supplies 11 frames for comparison with each of one
and two NumPy workers. All 88 frame comparisons passed the 1e-8 tolerance
on positions, velocities, forces, and all three energies. The largest absolute
force-component difference was 4.93e-12 (geometric mixing). The largest
absolute total-energy difference per particle was 6.05e-15 (explicit cross
coefficients). [Results for each mixing rule](reference.md#lennard-jones-mixtures)
and [raw accuracy measurements](../benchmarks/results/mixture/accuracy.csv)

For throughput, the explicit-cross case used 4,096 particles and one pinned
logical CPU on an Intel Core i9-12900K. Across three paired runs of 60 steps
after 10 warm-up steps, median throughput was 94.1 steps/s for MatterWeave
and 1,423 steps/s for LAMMPS, a factor of 15.1. Both timed loops exclude
trajectory dumps. MatterWeave computes frame energies each step and LAMMPS
reports thermodynamics at the loop boundaries. [Individual timings](../benchmarks/results/mixture/timing.csv)

To reproduce both tables, run the following command from the MatterWeave
checkout, selecting a logical CPU available on your machine.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 \
    python3 -m benchmarks.mixture --lmp /absolute/path/to/lmp \
    --out /tmp/matterweave-mixture-results
```

## Special bond weights

For a four-bead chain folded into three sides of a square of side 1.25, the
three springs start at their rest length. With LJ weights `0 0 0.5`, only
the two end beads contribute to the initial potential energy. At unit
epsilon and sigma and cutoff 2.5, half the shifted LJ energy is
-0.37869060096. The attractive force magnitude on each end is 1.1971684466688.
[Runnable analytic case](../examples/weighted-chain.json)

We compared two NVE trajectories against LAMMPS. The second system has 27
four-bead chains with two species, unequal masses, explicit unlike-pair LJ
coefficients, and nonzero weights at all three bond distances. Both engines
start from identical coordinates and velocities. Each row shows the largest
absolute differences over 11 frames (steps 0 through 100 at timestep 0.002)
and both one and two NumPy workers.

| Particles | LJ weights (1-2, 1-3, 1-4) | Force component | Total energy per particle |
| ---: | --- | ---: | ---: |
| 4 | 0, 0, 0.5 | 6.66e-15 | 1.25e-16 |
| 108 | 0.2, 0.6, 0.85 | 8.83e-15 | 2.96e-16 |

For 512 two-species chains (2,048 beads) on one pinned logical CPU, median
throughput was 584 steps/s for MatterWeave and 16,156 steps/s for LAMMPS
across three 60-step runs after 10 warm-up steps. The timing uses one NumPy
worker and one LAMMPS rank on an Intel Core i9-12900K. MatterWeave computes
energies at every step and LAMMPS reports them at loop boundaries.
[Per-worker accuracy](../benchmarks/results/special-bonds/accuracy.csv)
and [individual timings](../benchmarks/results/special-bonds/timing.csv)

Reproduce both tables with a LAMMPS executable that includes harmonic bonds.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 \
    python3 -m benchmarks.special_bonds --lmp /absolute/path/to/lmp \
    --out /tmp/matterweave-special-bonds-results
```

## Energy minimization

The serial MatterWeave minimizer and LAMMPS `min_style cg` relaxed identical
configurations at fixed volume, with `etol=0`, `ftol=1e-6`, `dmax=0.1`,
and budgets of 500 iterations and 5,000 evaluations. LAMMPS used its default
CG line search. Both engines stopped on the global force tolerance in both
cases. Distances below are compared for every distinct pair in each structure.

| System | MatterWeave final force norm | LAMMPS final force norm | Absolute total energy difference | Largest internal distance difference |
| --- | ---: | ---: | ---: | ---: |
| Compressed LJ pair | 9.44e-7 | 2.92e-11 | 3.89e-15 | 1.17e-8 |
| Four-bead molecular chain | 9.29e-7 | 5.55e-7 | 2.19e-14 | 5.80e-8 |

The LJ pair starts at separation 0.92 with unit epsilon and sigma and cutoff
2.5. Both final separations are within 2e-8 of the analytic minimum
`2^(1/6)`. The second system includes three harmonic bonds, two bending
angles, and half-strength 1-4 LJ. Its final potential energy in both engines
is -0.474206538651 in reduced units.
[Chain input](../examples/relax-chain.json) and [raw results and evaluation counts](../benchmarks/results/minimization/accuracy.csv)

To reproduce, use a LAMMPS executable with the MOLECULE package and run
`python3 -m benchmarks.minimize --lmp /absolute/path/to/lmp --out /tmp/mw-min-results`.

## Pressure tensor

An ideal gas and a fluid of eight strained four-bead chains each ran for
100 steps with masses 1 and 2. The chains include mixed species, an explicit
cross coefficient, scaled bonded-neighbor LJ forces, springs, bending, and
Fourier torsions. A shear deforms the starting coordinates before wrapping
the chains into the periodic box. Each of the Python, single-worker NumPy,
and two-worker NumPy runs was compared with LAMMPS at steps 0, 10, ..., 100.

| System | Largest scalar pressure difference | Largest difference in any tensor component |
| --- | ---: | ---: |
| Ideal gas | 8.67e-19 | 1.73e-18 |
| Strained chains | 3.75e-17 | 9.54e-17 |

The differences are absolute, in reduced pressure units. Independent tests
check all six virial components against energy derivatives under homogeneous
strain and the MPI pressure against NumPy as particles cross slab boundaries.
[Per-component measurements](../benchmarks/results/pressure/accuracy.csv)

Reproduce with `python3 -m benchmarks.pressure --lmp /absolute/path/to/lmp
--out /tmp/mw-pressure-results` using a LAMMPS build with harmonic bonds
and angles and Fourier dihedrals.

## Isotropic NPT

Four independent seeds each start an eight-particle ideal gas and a
64-particle shifted Lennard-Jones liquid from identical states in both engines.
Each run lasts 12,000 steps at timestep 0.004. Through step 100, sampled every
10 steps, the largest absolute differences across both systems were
2.42 × 10⁻¹³ in volume, 7.42 × 10⁻¹⁴ in scalar pressure, and 1.14 × 10⁻¹² in
total potential energy. [Short-trajectory errors](../benchmarks/results/npt/accuracy.csv)

For the liquid at target temperature 1.3 and pressure 2, the table averages
the four run estimates. Each run uses 901 observations from step 3,000
through step 12,000. Uncertainties are one standard error across seeds.

| Liquid observable | MatterWeave | LAMMPS |
| --- | ---: | ---: |
| Mean mass density | 0.6651 ± 0.0010 | 0.6656 ± 0.0014 |
| Volume variance | 16.8 ± 2.0 | 15.8 ± 1.0 |

For the ideal gas at temperature 1 and pressure 0.5, the equilibrium volume
follows a gamma distribution with mean 18 and variance 36. Starting every run
at the same volume with all three extended rates zero, both engines gave a
mean of 18.65 and an average within-run variance of 43.29. Those trajectories
did not recover the equilibrium fluctuations over the measured interval.
[Per-seed liquid and gas results](../benchmarks/results/npt/equilibrium.csv)

A separate stationarity check started 512 independent MatterWeave replicas
in the analytic equilibrium distribution, including the thermostat and
barostat rates. After 500 steps the volume mean was 18.25 and the variance
was 37.77. The maximum empirical CDF difference was 0.0316, within the 99%
bound of 0.0719. This check measures preservation of an equilibrium ensemble.
[Distribution results](../benchmarks/results/npt/ideal-distribution.csv)

To reproduce all three tables, run the following from the repository root
with NumPy installed and an external LAMMPS executable available.

```sh
python3 -m benchmarks.npt --lmp /path/to/lmp --out /tmp/matterweave-npt
```

### NPT target ramps

A separate comparison changes temperature and pressure targets linearly over
100 steps at timestep 0.004. It covers joint heating/compression, joint
cooling/expansion, pressure-only ramps, and temperature-only ramps for both
the ideal gas and liquid above, with seeds 23 and 41. Final targets are 20%
above their initial values for heating/compression and 20% below for
cooling/expansion. Each of the 16 comparisons checks all 101 frames.

The largest absolute differences were 3.84 × 10⁻¹³ in volume,
1.85 × 10⁻¹⁴ in temperature, 1.12 × 10⁻¹³ in pressure, and 1.28 × 10⁻¹²
in total potential energy. [Per-run errors](../benchmarks/results/npt-ramp/accuracy.csv)

Unit tests additionally check analytic linear interpolation, exact endpoint
values, target holding after the ramp, and exact checkpoint continuation at
steps zero, 13, 30, and 40 for a 30-step ramp. The CLI test splits a ramp
before its endpoint and resumes beyond it while comparing output and dump
bounds to the uninterrupted run.

```sh
python3 -m benchmarks.npt_ramp --lmp /path/to/lmp --out /tmp/matterweave-npt-ramp
```

## Custom integration hooks

The velocity-Verlet example uses the public custom-integrator interface.
Against LAMMPS `fix nve`, 125-particle fluid and bonded-chain runs matched
through 100 steps at timestep 0.002, sampled every ten steps. Maximum errors
were 5.33 × 10⁻¹⁵ in position, 4.06 × 10⁻¹⁴ in velocity, and 9.74 × 10⁻¹³
in force. [Measured differences](../benchmarks/results/custom-integrator/lammps.csv)

For a unit-mass particle in a unit-stiffness harmonic trap, the analytic
position and velocity at time 1 are `cos(1)` and `-sin(1)`. Halving the
timestep from 0.02 to 0.01 to 0.005 reduced both errors by approximately four
each time. The position errors were 1.40 × 10⁻⁵, 3.51 × 10⁻⁶, and 8.77 × 10⁻⁷.
[Harmonic convergence results](../benchmarks/results/custom-integrator/harmonic.csv)

The regression suite separately checks exact restart for a stateful custom
method, snapshot preservation, invalid outputs, and compatibility with earlier
checkpoint formats. Reproduce the physics measurements from the repository root.

```sh
python3 -m benchmarks.custom_integrator --lmp /path/to/lmp --out /tmp/matterweave-integrators
```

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

All 89 MatterWeave unit tests passed with NumPy installed. The suite also
checks isolated-pair energies and forces against the analytic LJ expression
and verifies mixture checkpoint continuation.
To repeat the unit checks from the MatterWeave repository root, run

```sh
python3 -m unittest discover -s tests -v
```

## Nose-Hoover chain validation

Twenty-four 100-step comparisons cover ideal gas and Lennard-Jones liquid,
NVT and NPT, constant and ramped temperature targets, and chain/substep
settings `(1, 1)`, `(3, 1)` and `(4, 3)`. NPT uses the same particle and
piston chain lengths. Every sampled observable agreed with LAMMPS within
1e-8 in reduced units; the largest absolute difference was 1.26e-12.
[Per-case errors](../benchmarks/results/chains/accuracy.csv)

Four independent ideal-gas runs of 48,000 steps each compared one-link and
three-link NPT thermostats. Measurements use every tenth step from 12,000
through 48,000. The analytic volume mean is 18 and variance is 36. Values
below average the per-run estimates; uncertainties are one standard error
across the four seeds, not errors computed from correlated frames.

| Chain length | Mean volume | Within-run volume variance |
| --- | ---: | ---: |
| 1 | 18.627 +/- 0.027 | 41.50 +/- 1.23 |
| 3 | 17.984 +/- 0.060 | 35.43 +/- 1.42 |

The three-link trajectories sampled these observables more closely in this
experiment. This is not a claim of ergodicity for every system or schedule.
[Raw per-seed observations](../benchmarks/results/chains/sampling.csv)

An independent stationarity check starts 512 replicas in each analytic
extended equilibrium distribution and advances 500 steps. For NVT, the final
kinetic-energy mean/variance were 12.05/11.87, compared with 12/12. For NPT,
the volume mean/variance were 17.83/37.39, compared with 18/36. Empirical CDF
differences were 0.0317 and 0.0348; both lie below the 99% DKW bound of
0.0719. This tests preservation of an equilibrium ensemble, separately from
relaxation of arbitrary initial conditions.
[Analytic-distribution measurements](../benchmarks/results/chains/stationarity.csv)

```sh
python3 -m benchmarks.nhchains --lmp /path/to/lmp --out /tmp/chains \
  --sampling-steps 48000
```

## Complete simulation protocol

An eight-particle ideal gas runs 60 heating steps under chained NVT, 60 NPT
equilibration steps and 60 NVE production steps in both engines. All 183
frames, including both copies of stage boundaries, agree within 1e-8.
The largest absolute differences were 1.50e-13 in kinetic energy and
1.25e-14 in temperature. Restarts before, inside and at the end of stages
reproduced positions, velocities and the cell exactly. A separate bond
minimization protocol recovered the analytic equilibrium length of 1.2
within 2.23e-16.
[Trajectory and restart measurements](../benchmarks/results/protocol/accuracy.csv),
[analytic bond result](../benchmarks/results/protocol/analytic.json)

```sh
python3 -m benchmarks.protocol --lmp /path/to/lmp --out /tmp/protocol
```

These new measurements use the same installed LAMMPS 22 Jul 2025 Update 4
reference executable, Python 3.14.4 and NumPy 2.5.5. CPU threads are limited
to one with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. The implementation
was checked against this checkout's `doc/src/fix_nh.rst` and `src/fix_nh.cpp`;
the reference executable's release differs from the source checkout.
