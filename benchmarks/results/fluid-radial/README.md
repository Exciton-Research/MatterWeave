# Born/Gaussian, Pedone and reference-fluid validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR and
MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.fluid_radial --lmp /path/to/lmp --out /tmp/fluid-radial-results
```

[Results](results.json) retain 121 matched cases, 769 source frames and
198 exact native continuations. Raw data, source decks, dumps, thermo and
midpoint checkpoints are included. No energy, force or pressure correction
is applied to matched controls.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 5.33e-15 |
| Force | 5.13e-15 |
| Potential energy | 4.45e-15 |
| Pressure tensor | 1.12e-16 |

Matched profiles include signed Born/Gaussian strengths, smooth centered
Gaussian limits, Pedone with/without inverse-power repulsion, two UFM
widths, harmonic repulsion, explicit typed coefficients, geometric/
arithmetic/sixth-power mixing, fractional molecular weights, cutoffs,
energy shifts, NVE/NVT/NPT and primitive image cells. There are 144
additional native point/sphere/body controls across four baths and three
cutoff modes, all with exact continuation. Twelve NVE refinement series
have drift ratios `3.9848` to `4.0001`.

Separate source audits retain Born/Gaussian's ignored pair cutoff,
Pedone's incorrect cutoff offset and UFM's core/tail cancellation limits.
The Born/Gaussian untruncated source law agrees with independent calculus
within `2.78e-17`. Pedone's predicted source-minus-native offset
`6.96452778849e-8` agrees within `6.24e-17`; forces agree. At r=1e-9,
source UFM energy/force are infinite; native values agree with independent
calculus within `1.34e-15` relatively. At r=6.5, native retains energy
`3.08095019529e-20` while source reports zero. Nonfinite source values
are strings in JSON and remain unchanged in the raw dumps.

The 158 independent 120-digit energy/derivative controls include subnormal
squared distances, scaled far tails and unit-scale changes; maximum relative
error is `1.97e-13`. Tests also cover Cartesian gradients,
all nine cell deformations, NumPy parameter scalars, source coefficient
imports, both JSON forms and continuation after inputs are deleted.

See [equations, mixing and source differences](../../../docs/fluid-radial.md).
