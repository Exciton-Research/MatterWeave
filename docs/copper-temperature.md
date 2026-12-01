# Finite-temperature FCC copper study

The committed design in `paper/copper-temperature-protocol.json` measures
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

## Numerical and statistical conventions

Lengths, energies and times are angstrom, eV and ps. Native mass is the
atomic mass multiplied by 1.0364269e-4; temperature targets are Kelvin
multiplied by 8.617343e-5 eV/K. These constants match the pinned source's
`src/update.cpp`. Final pressures use 160.2176634 GPa per eV/angstrom cubed;
source bar conversion retains its separately recorded constant.

Initial velocities are independent Gaussian Maxwell draws over all 3N
degrees of freedom. Neither center momentum nor speed is projected out.
The source also uses `compute_modify ... extra/dof 0`. Center-of-mass kinetic
fractions are retained. Using zero center momentum with a 3N thermostat
without accounting for the constrained degrees of freedom would change
the finite-system temperature interpretation.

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
isothermal stress slopes. No unverified 600-K experimental elastic numbers
are introduced. The [potential paper](https://doi.org/10.1103/PhysRevB.33.7983)
lists static elastic constants and vacancy formation energies among fitting
targets. Finite-temperature comparisons do not create a new parameterization
or establish universal physical accuracy. Quantum nuclei, electronic
temperature effects, larger sizes and longer sampling remain limitations.

## Reproduce

Install the arrays and research dependencies, then use fresh output paths:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature pilot --out build/cu-temperature-pilot --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 2
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature npt --out build/cu-temperature --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 16
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.copper_temperature nvt --out build/cu-temperature --lmp build/reference-extra/lmp --potential ../potentials/Cu_u3.eam --workers 24 --resume
```

Pilot seeds differ from production and pilot observations are excluded.
The collector requires committed definitions and checks the potential hash.
Resuming verifies every completed output and rejects changed definitions.
Worker failures remain recorded. Bulk trajectories and raw source inputs
remain in the local build directory until selected as published evidence.
