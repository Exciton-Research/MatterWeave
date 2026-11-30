# Implicit dielectric correction validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dielectric_correction --lmp /path/to/lmp --out /tmp/dielectric-results
```

[Results](results.json) retain 75 matched cases, 507 source frames,
108 exact native continuations and two separate source audits. Raw data,
input decks, dumps, thermo and midpoint checkpoints are included.
No energy, force or pressure correction is applied to matched cases.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Force | 3.02e-14 |
| Potential energy | 3.65e-15 |
| Pressure tensor | 4.32e-17 |

Matched controls cover bulk values 2, 5.2, 78 and 100, two global dielectric
scales, pair-specific profiles and cutoffs, fractional Coulomb molecular
weights, full Coulomb composition, NVE/NVT/NPT, ignored source energy shift
and primitive periodic images. The 72 additional native controls span
point/sphere/body particles, four baths, three cutoff modes and Coulomb
composition, all with exact continuation. Six NVE energy-drift refinement
series have ratios `4.00000` to `4.00004`.

Forty-two independent 100-digit profile/derivative controls include charge
products that overflow or underflow before the distance correction.
Their maximum relative error is `1.93e-13`. Tests additionally check
Cartesian gradients, all nine cell deformations, NumPy scalar settings,
source imports, both JSON forms and continued protocols without their
original input files.

The first source audit uses bulk coefficients 78, 40 and 12. Source uses
12 globally, matching an independent reconstruction within `6.94e-18`.
Native honors each pair's coefficient, differing by up to `.00981582` in
energy/force. The far-tail audit retains source energy zero and force
`-1.39431e-19` at r=3.5; native energy `-4.52908e-21` and force
`-8.21704e-20` agree with 100-digit calculus within `1.03e-14` relatively.

See [equations, composition and conventions](../../../docs/dielectric-correction.md).
