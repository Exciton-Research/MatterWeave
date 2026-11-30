# Generalized Mie validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with
EXTRA-PAIR and MOLECULE packages:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mie --lmp /path/to/lmp --out /tmp/mie-results
```

[Results](results.json) retain 37 source controls, 613 source frames and
60 exact continuations. Each source directory contains a relative
`in.run`, complete data and an atom dump. Dynamics cases also retain
the original diagonal or PairIJ coefficient data, thermodynamic JSON
and a native midpoint checkpoint. Copied directories run independently.
No source code is changed.

All three mixing rules, both source energy-shift modes, explicit unlike
overrides, fractional exponents, molecular weights and NVE/NVT/NPT are
tested. Both engines consume the same coefficient sections. LAMMPS's
Mie style does not export coefficients through `write_data`; the
archived `input.data` and `system.data` retain the actual source inputs.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Velocity | 4.86e-17 |
| Force | 3.11e-15 |
| Potential energy | 1.67e-15 |
| Kinetic energy | 1.22e-17 |
| Pressure component | 3.58e-18 |
| Cell vector | 0 |
| Native coefficient reimport | 0 |

A single-particle primitive cell sums all images within its cutoff and
is compared against 64 explicit source atoms. Per-cell energy differs
within `8.68e-17`, residual source force within `1.12e-16`, and pressure
within `4.34e-18`.

Sixteen independent 80-digit Decimal controls include the LJ limit,
fractional and subunit powers, and powers separated by about `1e-12`.
The maximum energy/force error scaled by `max(1,abs(reference))` is
`5.72e-16`. These validate the stable combined-power evaluation where
the source's direct subtraction becomes poorly conditioned.

Native force-shifted uniform/typed NVE energy refinement ratios range
from `3.99961` to `3.99999`. All 36 matched trajectories and 24 further
point/sphere/ellipsoid bath controls continue exactly. Permanent tests
also check analytic well depth, all Cartesian and nine affine
derivatives, smooth edges, molecular/self-image exclusions, malformed
coefficients and deleted-file protocol continuation.

[Equations, mixing, numerical conventions and import](../../../docs/mie.md).
