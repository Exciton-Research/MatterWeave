# Independent-axis NPT validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.anisotropic_pressure --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out aniso-results
python3 -m unittest tests.test_anisotropic_npt -v
```

The 64-particle LJ cases run 81 frames at reduced timestep 0.002,
with unequal masses and unequal initial velocity distributions along each
axis. They use constant targets, chains/substeps, or a temperature/pressure
ramp. The 256-particle nickel case runs 31 frames at 0.0002 ps using the
native ADP model and exact reference metal-unit conversions.

| Case | Largest position difference | Largest box-length difference | Largest force difference | Exact midpoint restart |
| --- | ---: | ---: | ---: | --- |
| LJ | 1.60e-14 | 0 | 3.01e-14 | Yes |
| LJ chains | 1.69e-14 | 0 | 4.12e-14 | Yes |
| LJ ramp | 1.69e-14 | 0 | 3.50e-14 | Yes |
| Nickel ADP | 2.31e-14 | 0 | 2.78e-13 | Yes |

LJ uses reduced units; nickel uses Angstrom, ps and eV. All six pressure
components are checked at completed velocities. Separate reference
computes serve barostat and thermodynamic output, avoiding cached pressure
from before final thermostat scaling. Reference temperature counts `3*N`
degrees of freedom and box dilation uses `fixedpoint 0 0 0`.

For constant-target LJ, final length ratios are approximately
`[0.99023,1.00307,1.01775]`, demonstrating independent shape response.
Maximum extended-energy changes per atom are 7.35e-8 (single thermostats),
7.65e-8 (chains) and 3.62e-8 eV (nickel). Ramped targets have no conserved
extended-energy claim. Time-reversal and timestep-convergence tests are
independent of the LAMMPS comparison.

For an ideal gas, the initial acceleration follows directly from
`V*P_aa=2*K_aa`. Its largest finite-step error falls from 1.044e-6 at
dt=0.001 to 2.592e-7 at dt=0.0005, approximately second order.

Version 16 checkpoints retain mode, all three piston rates and both
thermostats. Tests cover checkpoints before/during/after ramps, protocol
transitions, CLI extended-energy/pressure output and malformed metadata.
[Equations, scope and remaining pressure-control extensions](../../../docs/anisotropic-pressure.md)
