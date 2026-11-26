# Native mesh electrostatics and system import

The benchmark scripts run native MatterWeave calculations. LAMMPS 22 Jul
2025 Update 4 supplies independent development references. Environment details,
all repeated timings and raw errors are saved alongside this file.

## Charged systems and timing

`mesh_electrostatics.py` compares 64, 512 and 4096 jittered ions against direct
Ewald in LAMMPS, with orthorhombic and triclinic cells, both force schemes and
mesh/order convergence. Every finest-grid case agreed within 6.4e-8 per force
component in the tested reduced units. The 31-frame LJ/charged trajectory had
a maximum force difference of 6.16e-8 and position difference of 3.35e-11.

| Particles | Native PPPM mesh/order | Median full evaluation | Native direct Ewald median |
| --- | --- | --- | --- |
| 64 | 24^3 / 6 | 0.00119 s | 0.189 s |
| 512 | 48^3 / 6 | 0.00863 s | 10.38 s |
| 4096 | 96^3 / 6 | 0.07199 s | Not timed |

These are three-repeat, single-process energy/force/virial timings. PPPM
warm timings reuse the spectrum and real-space neighbor candidates, while
cold times are recorded separately. Direct Ewald timings refer to the native
Python reference, not LAMMPS. Mesh errors are finite and recorded per case.
Throughput on new cells or other systems must be measured independently;
the triclinic real-space path currently uses scalar all-pair searches.

At fixed duration 0.4, halving the NVE timestep from 0.004 to 0.002 reduced
maximum energy drift from 8.57e-7 to 2.13e-7. This check uses alpha 1.2,
cutoff 3.5, a 48^3 order-8 mesh and force-shifted LJ to suppress cutoff jumps.
The analytic CsCl Madelung energy differed by 2.20e-11.

## Existing 1500-molecule water system

`imported_water.py` reads the existing LAMMPS `examples/rdf-adf/data.spce`:
4500 particles, 3000 bonds and 1500 angles. LAMMPS separately reads the
unchanged source file. The source hash is recorded in `water.json`.
This comparison uses flexible harmonic bonds/angles with SPC/E nonbonded
coefficients; neither engine applies SHAKE/RATTLE in this benchmark.
Charges, time and velocities are explicitly converted between LAMMPS real
units and the native consistent units.

Across six frames at 0.1 fs:

| Measurement | Raw maximum difference |
| --- | --- |
| Position | 6.18e-10 Angstrom |
| Velocity | 2.44e-9 Angstrom/fs |
| Force component | 1.36e-5 kcal/mol/Angstrom |
| Whole-system potential energy | 0.02571 kcal/mol |
| Pressure tensor component | 0.01408 atm |

The larger raw energy error comes from LAMMPS's erfc polynomial, with a
smaller force/pressure contribution from its rounded `2/sqrt(pi)` constant.
The reference's optional Coulomb lookup table is disabled to isolate these.
The benchmark independently computes the exact-minus-approximate real-space
contributions at the initial frame. After accounting for these known
reference approximations, residuals are 2.39e-8 kcal/mol in energy,
1.92e-8 kcal/mol/Angstrom in force and 1.09e-7 atm in pressure. Both raw
and diagnosed errors are retained; neither simulation is altered to match
the other's approximations. A native mesh change from 96^3 to 128^3 also
changed the initial electrostatic energy by only 1.74e-8 kcal/mol and force
components by 2.07e-8 kcal/mol/Angstrom in a separate convergence check.

## Combined rigid-water simulation and restart

`rigid_water.py` generates a self-contained JSON case from the same source
snapshot and runs native PPPM, RATTLE, Nose-Hoover NVT and pressure measurement
together. The model has 4500 distance constraints, leaving 9000 active degrees
of freedom. Over 50 steps of 1 fs, maximum distance error was 8.17e-13 Angstrom.
Temperature started at 300 K and finished at 300.85 K. Maximum extended-energy
drift per atom was 4.35e-5 kcal/mol.

Saving at step 25 and restarting reproduced every remaining position,
velocity, conservative force, constraint force, pressure component and
extended energy exactly. The initial 51-frame run took 152.55 seconds,
including measurements and checkpoint output. This baseline used scalar
constraint projections; [subsequent batching measurements](../constraints-and-charmm/README.md)
reduced the same run to 33.42 seconds with the same diagnostic values.
The unconstrained force-evaluation table above does not describe the full
constrained simulation. `rigid-water.json` records the original
these measurements. This short check does not establish equilibrium water
properties.

## Reproduction

From the MatterWeave repository root, with NumPy and a development LAMMPS
executable:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mesh_electrostatics --lmp /path/to/lmp --out mesh-results
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.imported_water --lmp /path/to/lmp \
  --data /path/to/lammps/examples/rdf-adf/data.spce --out water-results
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.rigid_water \
  --data /path/to/lammps/examples/rdf-adf/data.spce --out rigid-water --steps 50
python3 -m unittest discover -s tests -v
```

Permanent tests check energy gradients across assignment orders, all six
cell derivatives, charged-background/exclusion conventions, neighbor reuse,
NVE conservation, exact NVE/NVT/NPT restarts, malformed data files, sparse
atom IDs, image flags, explicit coefficient conversion, CLI execution and
protocol continuation after deleting the imported source file.

The full suite passes 159 tests with NumPy, from source and from the installed
wheel. Without third-party packages, 83 tests pass and 76 array-dependent
tests skip. Eleven pre-expansion checkpoint cases still continue exactly.

[Mesh conventions and limitations](../../../docs/mesh-electrostatics.md) and
[import fields and unit conversions](../../../docs/system-import.md)
