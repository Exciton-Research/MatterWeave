# Nonhydrostatic stress dynamics validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.stress_pressure --lmp /path/to/lmp --out stress-results
python3 -m unittest tests.test_stress_npt -v
```

Five comparisons cover 485 frames of a 64-particle LJ mixture with
unequal masses, a tilted cell, nonzero normal deviatoric stresses and
all three nonzero shear targets. The hydrostatic pressure is 0.05;
deviatoric components in xx,yy,zz,xy,xz,yz order are
`[0.02,-0.01,-0.01,0.003,-0.002,0.004]`.

| Case | Frames | Largest position difference | Largest tilt difference | Exact restart |
| --- | ---: | ---: | ---: | --- |
| Constant stress, dt=0.002 | 81 | 2.12e-6 | 2.48e-6 | Yes |
| Constant stress, dt=0.001 | 161 | 1.06e-6 | 1.24e-6 | Yes |
| Chains/substeps | 81 | 2.12e-6 | 2.48e-6 | Yes |
| Temperature/hydrostatic ramp | 81 | 2.23e-6 | 2.60e-6 | Yes |
| Reference reset every 17 steps | 81 | 2.12e-6 | 2.48e-6 | Yes |

Same-state force differences are below 2.25e-15 and pressure differences
below 1.12e-16. Native dynamics use the symmetric shear splitting described
in [six-component NPT](../../../docs/triclinic-pressure.md), explaining
the finite-timestep trajectory differences from LAMMPS. They decrease
with timestep refinement. All reference settings use `fixedpoint 0 0 0`,
`flip no`, six independent stress components, full 3*N temperature degrees
of freedom and separate barostat/output pressure computes.

The native extended-energy error per particle, including the reference-cell
strain potential whose derivatives match the piston forces, decreases from 8.85e-8 to
2.26e-8 when dt halves. Resets and ramps have no conserved-energy claim.
The initial ideal-gas strain-acceleration tensor follows independently
from kinetic pressure and the reference external tensor; its maximum
error falls from 1.316e-6 to 3.297e-7 when dt halves from 0.001 to 0.0005.

Tests additionally verify all six derivatives of the Green-strain work
formula, time reversal with fixed reference/targets, zero-deviatoric
equivalence to TriclinicNPT, reference preservation before/after resets,
exact continuation during ramps and protocol transitions, CLI output,
and rejection of missing reference state before replacing a checkpoint.

[Equations, reference-cell interpretation and remaining scope](../../../docs/stress-control.md)
