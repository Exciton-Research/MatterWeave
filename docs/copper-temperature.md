# Finite-temperature FCC copper study

This guide preserves the earlier four-parent, full-3N study and its original
observations. The separate [eight-parent temperature--volume study](copper-confirmation.md)
uses longer runs, projected center momentum, explicit 3N-3 thermal counts
and warm-at-cold-volume controls. Those changed conditions define a new cohort.

The committed design in `benchmarks/protocols/copper-temperature-protocol.json` measures
expansion between 300 and 600 K and finite-strain isothermal stiffness under
the same `Cu_u3.eam` potential as the static study. Four independent replicas
at 108 and 256 atoms give 16 NPT trajectories. Each lasts 16 ps at a 2-fs
timestep, with a primary half-open interval [4,16) ps. A perfect crystal is
the starting configuration, not a sample asserted to be equilibrated.

Each replica's mean instantaneous lattice parameter defines its fixed-volume
cell for six paired NVT branches: positive and negative isotropic, uniaxial
and simple-shear strains of magnitude 0.005. The branches last 12 ps, with
primary interval [4,12) ps. Two 108-atom replica-zero cases additionally use
strain 0.01 as a sensitivity check. These 108 branches are paired observations
of 16 parent replicas, not 108 independent stiffness measurements.
The `lattice` CSV column is always the volume-equivalent cubic length
`V^(1/3)/s`. It is the lattice parameter of the cubic NPT cell; a strained
NVT cell need not be cubic, and its axial lengths must be read from the cell.
Each NVT branch restarts its step/time clock at zero after deformation;
its time axis is not the parent NPT clock.

## Numerical and statistical conventions

Lengths, energies and times are angstrom, eV and ps. Native mass is the
atomic mass multiplied by 1.0364269e-4; temperature targets are Kelvin
multiplied by 8.617343e-5 eV/K. These constants match the pinned source's
`src/update.cpp`. Final pressures use 160.2176634 GPa per eV/angstrom cubed;
source bar conversion retains its separately recorded constant.
The study collector performs the explicit Kelvin and GPa conversions in
its CSV output. Generic engine/checkpoint workflows retain native numeric
units; preserve the same conversions when creating a new physical-observation
CSV. Workbench metadata supplies labels and does not transform numeric values.

Initial velocities are independent Gaussian Maxwell draws over all 3N
degrees of freedom. Neither center momentum nor speed is projected out.
The source also uses `compute_modify ... extra/dof 0`. Center-of-mass kinetic
fractions are retained. Using zero center momentum with a 3N thermostat
without accounting for the constrained degrees of freedom would change
the finite-system temperature interpretation.

The completed NPT cohort has mean COM kinetic fractions of 2.50% and 6.71%
at 108 atoms (300 and 600 K), and 3.04% and 1.04% at 256 atoms. Individual
roots differ widely and remain nearly fixed across the primary blocks.
The canonical Maxwell expectation with all 3N components is 1/N: 0.93%
and 0.39% at these sizes. Four roots and agreement of total temperature
do not certify the velocity distribution or thermalization of internal
motion. These observations limit the canonical interpretation of the
reference volumes and expansion comparison. All roots are retained, with
no post hoc COM projection or temperature correction. A longer independent
confirmation with explicitly controlled momentum and consistent thermal
degrees of freedom remains a scientific follow-up.

NPT uses MTK and three-link particle and piston thermostat chains, damping
times 0.1 and 1 ps, and an origin fixed point. NVT uses Langevin temperature
control with damping 0.1 ps. Opposite strains, modes and secondary amplitudes
of each native parent share their bath stream. Source stochastic draws
differ, so long NVT trajectories are compared through measurements rather
than exact frame equality. Before production, an 80-step deterministic NPT
comparison checks coordinates, velocities, forces, box, energy and pressure.

References are the [EAM manual](https://docs.lammps.org/pair_eam.html),
[Nose-Hoover manual](https://docs.lammps.org/fix_nh.html),
[Langevin manual](https://docs.lammps.org/fix_langevin.html) and
[unit conventions](https://docs.lammps.org/units.html), with corresponding
parent source files `src/MANYBODY/pair_eam.cpp`, `src/fix_nh.cpp`,
`src/fix_langevin.cpp` and `src/update.cpp`.

Whole root replicas determine pointwise Student intervals. Frames and
branches are not extra independent samples. Report early/late means,
2-ps blocks, temperature and pressure behavior, both sizes and both strain
amplitudes. These diagnostics do not establish equilibration of every slow
mode or calibrated interval coverage. No estimate is rejected because it
disagrees with the target or experiment.

## Physical comparisons

The complete NPT cohort gives the following native finite-interval results,
using all four replicas at each temperature:

| Atoms | Mean a at 300 K (angstrom) | Mean a at 600 K (angstrom) | Log expansion (1e-6/K) | Approximate interval (1e-6/K) |
| --- | --- | --- | --- | --- |
| 108 | 3.632485 | 3.650070 | 16.098 | [13.311,18.885] |
| 256 | 3.632302 | 3.651566 | 17.632 | [16.996,18.268] |

The matched source estimates are 16.098 and 17.632 in the same units.
The certified matching-interval value is 17.827 and lies inside both
native intervals. The 256-atom point differs by -1.09%; these approximate
intervals do not quantify all material or equilibration errors. The two
sizes do not establish an asymptotic size limit.

The [NIST SRM 736 certificate](https://tsapps.nist.gov/srmext/certificates/archives/736.pdf),
revised 7 October 1990, page 1, reports length relative to 293 K: 117 parts
per million at 300 K and 5480 at 600 K. Compare the simulated length ratio
with 1.005480/1.000117 and its logarithm divided by 300 K. A finite-interval
logarithmic expansion coefficient is not a differential coefficient at one
temperature. Do not convert rounded certificate entries into an invented
independent error distribution.

The 300-K stiffness context is the present-measurement row in Table III of
[Overton and Gaffney (1955)](https://doi.org/10.1103/PhysRev.98.969).
Its ultrasonic adiabatic response differs thermodynamically from simulated
isothermal normal stress slopes. In the cubic linear-response limit the
thermal conversion leaves C44 unchanged; see equation 2 of
[Li et al. (2021)](https://doi.org/10.1016/j.matdes.2020.109282).
The native 300-K C44 means, 69.18 and 69.15 GPa at the two sizes, are about
8.3% below the measured 75.4 GPa. That shear difference cannot be assigned
to the adiabatic correction alone. Finite strain, sampling and model limits
remain. Converting the normal stiffnesses also needs heat capacity and
differential expansion; the finite-interval expansion coefficient is
insufficient. No unverified 600-K experimental elastic numbers
are introduced. The [potential paper](https://doi.org/10.1103/PhysRevB.33.7983)
lists static elastic constants and vacancy formation energies among fitting
targets. Finite-temperature comparisons do not create a new parameterization
or establish universal physical accuracy. Quantum nuclei, electronic
temperature effects, larger sizes and longer sampling remain limitations.

## Reproduce

Run from the engine repository root so the benchmark modules resolve. Install
the arrays extra for collection and analysis, Matplotlib for the figures,
and the GUI's media extra for movie publication and verification:

```sh
python3 -m pip install -e '.[arrays]'
python3 -m pip install matplotlib
python3 -m pip install -e '../matterweave-gui[media]'
```

The collection, figure and media environment records identify the versions
used for the archived results. The LAMMPS executable and potential must also
be available at the paths below. Use fresh output paths:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature pilot --out build/cu-temperature-pilot --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature npt --out build/cu-temperature --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 16
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature nvt --out build/cu-temperature --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 24 --resume
python3 -m benchmarks.copper_temperature_analysis --data build/cu-temperature
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature_controls drift --data build/cu-temperature --out build/cu-temperature/timestep-controls --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam --workers 6
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature_controls timing --data build/cu-temperature --out build/cu-temperature/throughput --lmp build/reference-extra/lmp --potential /path/to/lammps/potentials/Cu_u3.eam
```

Pilot seeds differ from production and pilot observations are excluded.
The collector requires committed definitions and checks the potential hash.
Resuming verifies every completed output and rejects changed definitions.
Worker failures remain recorded. Bulk trajectories and raw source inputs
remain in the local build directory until selected as published evidence.

## Timing boundaries and trajectory controls

Six fixed-phase NVE cases compare 1-, 2- and 4-fs timesteps over 2 ps at
both sizes, starting from the same saved phase. Recorded energy maxima use
the ten-step observation cadence. Native all-step maxima are also retained.
This checks deterministic integration; it does not bound thermostat-induced
bias in NPT or NVT statistics.

All six pairs completed. Maximum absolute energy deviations from the initial
energy, in eV/atom over 2 ps, are:

| Atoms | Timestep (fs) | Native recorded | Native every step | LAMMPS recorded |
| --- | --- | --- | --- | --- |
| 108 | 1 | 2.430e-6 | 2.520e-6 | 2.430e-6 |
| 108 | 2 | 7.244e-6 | 7.244e-6 | 7.244e-6 |
| 108 | 4 | 2.821e-5 | 2.974e-5 | 2.821e-5 |
| 256 | 1 | 2.001e-6 | 2.027e-6 | 2.001e-6 |
| 256 | 2 | 5.604e-6 | 6.928e-6 | 5.604e-6 |
| 256 | 4 | 1.837e-5 | 2.331e-5 | 1.837e-5 |

The recorded physical cadence changes with timestep. An observed maximum
need not equal an all-step or continuous-time maximum. These are deterministic
saved-phase diagnostics, without statistical error bars or a long-time drift
guarantee.

Isolated timings run after production workers finish. Each engine uses one
process/thread and the same pinned CPU, initial phase, potential and 2-fs
timestep. Three 2,000-step (4-ps) trials per size alternate engine order.
The native public frame API constructs each completed frame and measures
energy/pressure every step; its integration clock includes force setup and
excludes model loading and file output. The source Loop clock excludes
setup, requests energy/pressure every step through `fix ave/time`, and
prints observations every ten steps. Both boundaries and every trial are
recorded. Process peak RSS includes the executable/interpreter and model
setup. The pinned CPU is not reserved, and unrelated host workloads remain
uncontrolled. These measurements do not establish larger-system scaling or
universal engine performance.
The six source integration loops last 0.10-0.28 s. Their short duration and
the unreserved host limit precision of speed comparisons; retain all trials
and their observed ranges.

## Published observations and browser analysis

The curated dataset is `benchmarks/results/copper-temperature/`. It retains
complete native and source scalar observations for all 124 cases, original
receipts, saved phases, controls, timing records and two selected coordinate
series. Pilot observations and interrupted reporting-preflight outputs remain
excluded in the local build directory. Published reanalysis verifies the
complete scalar records and reproduces the stored estimates without needing
unpublished source screens or dump files.

With the GUI's media extra available, a reproduction can
be curated and verified as follows:

```sh
python3 -m benchmarks.publish_copper_temperature publish --data build/cu-temperature --drift build/cu-temperature/timestep-controls --timing build/cu-temperature/throughput --out build/cu-temperature-published
python3 -m benchmarks.publish_copper_temperature verify --out build/cu-temperature-published
python3 ../../papers/generate_copper_temperature.py --data build/cu-temperature-published
```

In the browser workbench's **Analysis** page, choose **Experiment summary**
and load the dataset's `summary.json`. Matching NPT
replicas support lattice and volume comparisons; select individual tensor
components to inspect strain branches. Declared units are angstrom, eV,
GPa, K and ps. Analysis windows remain integration-step bounds even when
axes display physical time. Different strain signs/modes do not receive a
combined replica interval. Derived stiffness intervals belong to the whole
paired-root analysis rather than to a pool of branch frames.

The 300- and 600-K movies show every recorded frame from their corresponding
108-atom replica-zero NPT run. Their titles identify target temperature,
not the instantaneous temperature of every frame. Receipts retain physical
steps, display fps and camera; no dynamics is interpolated. Particle radii
are display choices. The final recorded coordinates must match the saved
checkpoint exactly. Autoscaling the view fits the current cell; use the
measurements, rather than apparent screen size, for quantitative expansion.
