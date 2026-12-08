# Engine reliability, conservative forces and MPI fluids

Native [ADP](angular-metals.md) supports the nickel and Al-Cu parameter
files used in the linked comparisons. [Independent-axis NPT](anisotropic-pressure.md) matches LAMMPS for
LJ fluids and ADP nickel, including chains, ramps and exact restart.

Native [point and shielded charge equilibration](charge-equilibration.md)
includes atomic self energy and matching forces, minimization and
updated charges throughout dynamics, output and exact restart.
[Measured LAMMPS comparisons](../benchmarks/results/charge-equilibration/README.md)

For molecular models, see
[CHARMM conventions](charmm.md) and
[constraint/peptide measurements](../benchmarks/results/constraints-and-charmm/README.md).
In the recorded 1500-molecule constrained-water benchmark, the batched
implementation ran 4.72 times faster than the pre-batching installed baseline, with exact agreement in all stored
state, force, pressure and energy values. This comparison includes three
full-trajectory trials rather than isolated projection timing.

The engine rejects nonfinite particle states before publishing completed
frames, validates checkpoint metadata, and checks frame contents before atomic
checkpoint replacement. Failed writes preserve the previous file. Tests cover
drift overflow, composed-force overflow, malformed metadata, and CLI errors.

## Conservative force options

Use `LennardJones(cutoff_mode="force_shift")` or the same option on
`LennardJonesMixture` to make energy and force continuous at the cutoff.
This is the shifted-force LJ interaction, corresponding to LAMMPS
`pair_style lj/smooth/linear`. Each type pair uses its own cutoff. Existing
energy-shifted LJ remains the default. No tail correction is included.

Use `TabulatedPair(..., interpolation="hermite")` for a cubic energy in each
radial interval with force equal to its exact negative derivative. Endpoint
energies and forces define the cubic. The existing independently interpolated
energy and force remain available as `interpolation="linear"`. Hermite mode
is intentionally different from LAMMPS `table linear`. Set the final energy
and force to zero for a continuous cutoff and check table resolution for
overshoot. [Equations, references and conventions](reference.md#built-in-interactions)

Both options work with the reference and NumPy backends, run files,
special-bond weights, pressure and restart. Force-shifted LJ also works in MPI.

## Extended energy and reversibility

For constant-target NVT/NPT, `Frame.extended_energy` includes the thermostat
coordinates and rates. NPT adds pressure-volume and piston kinetic terms.
The coordinates are advanced using the same symmetric splitting as the
thermostat rates and are saved in checkpoints. This adds a diagnostic without
changing the particle equations.

Energy diagnostics explicitly convert thermostat scalars to ordinary
floats before summation. This keeps the saved frame identical after JSON
restores its chain state: Python 3.12+ compensates sums of native floats,
but sums of NumPy scalars otherwise follow a different rounding path.
The correction can change earlier diagnostic values at roundoff, while
leaving particle trajectories and thermostat evolution unchanged.

The CLI exposes it for single runs:

```sh
matterweave --input examples/nvt-liquid.json --extended-energy --checkpoint nvt.npz
matterweave --resume nvt.npz --steps 100 --extended-energy
```

Target ramps and other integrators return `None` for this diagnostic; the CLI
rejects ramps and protocols with `--extended-energy`. A conserved quantity
does not establish equilibration or correct sampling. Old checkpoints without
thermostat coordinates start at a fresh additive diagnostic offset while
retaining the saved particle trajectory and thermostat rates.

Tests reverse velocities and thermostat/barostat rates and check return to
the initial state. They also check exact restart of the extended energy and
second-order error reduction, both with and without conservative bond forces.
For an eight-particle force-free system over one
reduced time unit, halving the timestep from 0.002 to 0.001 gave:

| Ensemble | Maximum energy excursion at 0.002 | At 0.001 | Reduction |
| --- | ---: | ---: | ---: |
| NVT, three links | 3.446e-5 | 8.616e-6 | 4.00 |
| NPT, single links | 2.387e-5 | 5.966e-6 | 4.00 |
| NPT, three links | 4.113e-5 | 1.028e-5 | 4.00 |

The NVT extended energy agreed with LAMMPS within 5.33e-15 across 101 frames.
The existing 36 NVT/NPT trajectory comparisons (gas/liquid, chain lengths,
substeps and ramps) also passed after coordinate tracking was added.

## Measured force agreement and energy conservation

On matched 216-particle, 100-step runs with one and two NumPy workers, shifted
force LJ agreed with LAMMPS 22 Jul 2025 Update 4 within 5.39e-13 per force
component and 5.79e-15 in total energy per particle. The cases covered pure LJ
and a mixture with unequal masses and different like-pair cutoffs. A Hermite
table reproducing `U=(2-r)^2` matched the analytic two-body separation within
5.78e-8 after 500 steps of 0.001. Finite-difference tests also check forces
against energy derivatives, including internal table nodes.

For a seeded 216-particle fluid over two reduced time units, the largest
absolute total-energy change per particle was:

| Cutoff convention | Timestep 0.002 | Timestep 0.001 |
| --- | ---: | ---: |
| Energy shift | 1.183e-4 | 2.839e-5 |
| Force shift | 9.437e-5 | 2.362e-5 |

These are different physical interactions. The table describes this case;
it does not establish a universal improvement for every state or timestep.

## CPU and MPI measurements

Reusing displacement and wrapping arrays removed temporary allocations in the
pair kernel. Seven alternating baseline/current timings of 4,096 particles
over 160 integration steps gave median times of 0.7637 and 0.7212 seconds,
respectively (5.9% higher throughput). Initialization was excluded. Across
972 frames, particle arrays, energies and pressure tensors were bit-identical,
including LJ mixtures, NVE/NPT, and one, two and four workers.

Phase profiling of 4,096-particle fluids and bonded chains over 80 steps gave
median integration times of 0.3325 and 0.3680 seconds. Four-column CSV
formatting and writing took about 0.00024 and 0.00031 seconds, respectively,
to a temporary local file. Force and neighbor work dominate these examples.
These measurements do not cover large trajectory dumps or network storage.

MPI transports masses and types with particle IDs, supports LJ mixtures,
and reuses candidate neighbors with a positive skin. Its fixed-box x-slab
decomposition requires slab width at least cutoff plus skin. Cache rebuilds
also track changes in local and halo membership. Communication remains
sequential with force computation. [API and remaining scope](mpi.md)

On a 1,728-particle fluid with two local ranks, median throughput over three
100-step trials increased from 122.6 to 180.7 steps/s with skin 0.3 (1.47x).
Total neighbor builds after initialization dropped from 200 to 59 across the
two ranks. The timed benchmark checks final states against fresh searches.
This is a single-host result, not a cluster scaling measurement.

A separate mixture test with nonconsecutive types, unequal masses, large
integer IDs and boundary crossings agreed with the single-node engine within
4.45e-16. A checkpoint written on two ranks resumed on three with the same
bound. Existing crossing checks, the four-rank accuracy suite, injected write
failure tests, and legacy checkpoint loading passed. MPI format version two
stores mass/type in 72-byte records; version-one files remain readable.

The measurements used an Intel Core i9-12900K, Python 3.14.4 and NumPy 2.5.5.
MPI used the existing MPICH runtime on the same host. Raw results and environment
records are in [benchmarks/results/engine-upgrades](../benchmarks/results/engine-upgrades/).

## Reproduce

From the MatterWeave checkout with the appropriate optional extras installed:

```sh
python3 -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.engine_upgrades --out results \
    --lmp /path/to/lmp
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.energy_conservation \
    --side 6 --duration 2 --cutoff-mode force_shift > force-shift.csv
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.energy_conservation \
    --side 6 --duration 2 --cutoff-mode energy_shift > energy-shift.csv
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.profile_md --side 16 \
    --steps 80 --workers 1 --repeats 3 --out profile
OPENBLAS_NUM_THREADS=1 python3 -m benchmarks.kernel_allocations \
    --baseline /path/to/baseline/matterweave/array_md.py --out allocation
PYTHONPATH=/path/to/baseline python3 benchmarks/checkpoint_compatibility.py \
    write --out compatibility
PYTHONPATH=. python3 benchmarks/checkpoint_compatibility.py check --out compatibility
mpiexec -n 2 python3 -m mpi4py -m tests.mpi_mixture write mixture.mwmpi
mpiexec -n 3 python3 -m mpi4py -m tests.mpi_mixture read mixture.mwmpi
mpiexec -n 3 python3 -m mpi4py -m tests.mpi_legacy legacy.mwmpi
OPENBLAS_NUM_THREADS=1 mpiexec -n 2 python3 -m mpi4py -m benchmarks.mpi_neighbors
```

The allocation benchmark executes the pair-force function from a supplied
trusted baseline source file in the current engine. The recorded baseline is
commit `0408a1f`, prior to these changes. Timings alternate order, and the
correctness comparison runs before timing. LAMMPS needs EXTRA-PAIR for the
shifted-force comparison. Omitting `--lmp` runs the analytic checks alone.
