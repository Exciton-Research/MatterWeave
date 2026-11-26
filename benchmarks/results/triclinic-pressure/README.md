# Six-component pressure dynamics validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.triclinic_pressure --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out tri-results
python3 -m unittest tests.test_triclinic_npt -v
```

LJ runs contain 64 particles with unequal masses and an initially tilted
cell. The native integrator uses a symmetric shear splitting that differs
from LAMMPS at finite timestep; see the [equations and rationale](../../../docs/triclinic-pressure.md).

| Case | Frames | Largest position difference | Largest tilt difference | Largest same-state force difference |
| --- | ---: | ---: | ---: | ---: |
| LJ, dt=0.002 | 81 | 1.88e-6 | 2.21e-6 | 1.35e-15 |
| LJ, dt=0.001 | 161 | 9.43e-7 | 1.10e-6 | 1.35e-15 |
| LJ chains/substeps | 81 | 1.89e-6 | 2.21e-6 | 1.35e-15 |
| LJ temperature/pressure ramp | 81 | 1.98e-6 | 2.32e-6 | 1.35e-15 |
| ADP nickel, 256 atoms | 31 | 2.53e-10 | 2.82e-10 | 1.95e-14 |

Same-state pressure differences remain below 2e-16 in the respective
energy/volume units. Exact midpoint restart passes for all five runs.
LJ uses reduced units; nickel uses Angstrom, ps and eV with explicit
conversion from LAMMPS metal pressure and temperature units.

The native constant-target LJ extended-energy error per particle falls
from 7.53e-8 to 1.88e-8 when dt halves, approximately second order.
The ideal-gas initial shear-acceleration error falls from 3.73e-7 at
dt=0.001 to 9.33e-8 at dt=0.0005. Unit tests independently verify full
cell/particle time reversal, chain and ramp restarts, CLI continuation,
NPT-to-NVE stage changes and rejection of invalid cell/rate metadata.

Reference settings use `tri`, `mtk yes`, `fixedpoint 0 0 0`, `flip no`,
full `3*N` temperature degrees of freedom and separate barostat/output
pressure computes. The reference is only used for validation; execution
and restart use the native engine.
