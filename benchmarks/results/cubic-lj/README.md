# Cubic LJ validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cubic_lj --lmp /path/to/lmp \
  --out /tmp/cubic-lj-results
```

[Results](results.json) retain 33 source controls, 385 source frames and
34 exact continuations. Source folders contain portable `in.run`, full
particle/coefficient data and dumps. Dynamic folders include thermo JSON
and native midpoint checkpoints. Source code is unchanged.

Eighteen typed controls cover three mixing rules, explicit/diagonal
coefficients, fractional molecular weights and NVE/NVT/NPT. Three uniform
controls and a cutoff-crossing trajectory also continue exactly. Nine
static controls probe both sides of the splice, the exact cutoff and
adjacent representable distances. Two primitive image controls compare
against 64/128 source particles.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Velocity | 5.21e-17 |
| Force | 4.27e-14 |
| Energy | 7.11e-15 |
| Kinetic energy | 1.05e-17 |
| Pressure component | 2.56e-15 |
| Cell vector | 0 |

Twenty-four independent 80-digit polynomial checks agree within
`3.08e-15` scaled error. Native cutoff factorization preserves energy
`-1.18448e-31` just below cutoff where the expanded source expression
gives `-2.22045e-17`; raw values and forces are recorded. At cutoff both
implementations return zero. The splice matches energy, force and
curvature, while cutoff continuity applies to energy and force.

NVE refinement ratios are `4.0001713` and `4.0000426`. All 22 source
trajectories and 12 native point/sphere/oriented-body bath controls
continue exactly. Tests cover Cartesian/nine affine work, stable limits,
sixth-power mixing extremes, domains, imports and deleted-file protocols.

[Equations, mixing and numerical conventions](../../../docs/cubic-lj.md).
