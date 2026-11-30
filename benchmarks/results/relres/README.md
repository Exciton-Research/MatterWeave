# Relative-resolution LJ validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.relres --lmp /path/to/lmp --out /tmp/relres-results
```

[Results](results.json) retain 88 matched cases, 592 source frames,
78 exact native continuations and a separate source endpoint-slope audit.
Raw data, decks, dumps, thermo and midpoint checkpoints are included.
No source energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Force | 3.56e-14 |
| Potential energy | 3.50e-15 |
| Pressure tensor | 2.78e-17 |

Profiles include hybrid, fine-only and coarse-only LJ legs, sharp internal
and outer limits, shifted/unshifted energies, all three mixing rules with
three site categories, explicit typed cutoffs, fractional molecular
weights, NVE/NVT/NPT and primitive self images. Thirty-six additional
native point/sphere/body controls across four baths and three cutoff
modes all continue exactly. Three NVE refinement series have drift ratios
`3.99998` to `4.0000`.

There are 151 independent 110-digit source-polynomial controls, including
all native cutoff modes and a relative tail check; maximum reported scaled
error is `2.23e-16`. Tests additionally check Cartesian gradients, all nine
cell changes, fine-only equivalence to smooth LJ, explicit mixing overrides,
source imports, NumPy scalars and continued protocols without original files.

The separate audit reproduces source's coarse-side slope sign: left
`-.40754501` and right `.40754827` around the switching endpoint, compared
with analytic coarse LJ slope `.40754910`. Native follows the literal
source force and retains a conservative energy. OPENMP and KOKKOS inherit
the base initialization. The source manual's claim of continuous force
slope does not hold for that inspected coarse-side polynomial.

See [equations, inputs, mixing and source conventions](../../../docs/relres.md).
