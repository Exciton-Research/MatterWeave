# Gaussian angular free-energy validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.gaussian_angles --lmp /path/to/lmp \
  --out /tmp/gaussian-angle-results
```

[Results](results.json) retain 38 matched source controls, 182 frames and 24
exact native continuations. Source folders contain portable input decks,
angle coefficients, molecular data and dumps. Dynamic folders additionally
retain thermo JSON and midpoint checkpoints. Four numerical audits retain
their unchanged source decks, dumps and complete source output separately
from the matched controls. No source code is changed.

Twelve dynamics cases cover single/two/three-component distributions and
signed temperature under NVE/NVT/NPT. Twenty-four angular scans cover both
tails, centers and competing components. Two dimensional static cases verify
the explicit source Boltzmann constants for `real` and `metal` units. Twelve
additional native ensembles cover point/sphere/body motion and
NVE/NVT/NPT/Langevin. Every dynamic case continues bitwise.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.11e-15 |
| Velocity | 4.52e-17 |
| Force | 3.02e-13 |
| Energy | 1.16e-14 |
| Kinetic energy | 6.51e-18 |
| Pressure component | 1.54e-16 |
| Cell vector | 0 |

Twenty-four independent 90-digit calculations agree within `2.52e-16`
scaled error. Native NVE refinement ratios are `3.9999376` and `4.0000807`.
Tests additionally verify harmonic single-component identities, every
Cartesian/nine affine derivative, winding invariance, stationary collinear
limits, large prefactors, coefficient immutability and deleted-input
continuation in both JSON forms.

The small-sine audits show source maximum force errors of `19.19984` and
`59.541868` for angles near zero/pi, respectively. Native angular work
agrees independently within `1.67e-16` scaled error. The width-`1e-4`
underflow case has native energy `799997.9709895924` and maximum force
`14545454.54545`, matching the harmonic identity; source forces are nonfinite.
The prefactor-overflow case likewise produces nonfinite source forces while
native energy is `-285.4302349902038` and its stationary force is zero.
[Equations and numerical conventions](../../../docs/gaussian-angles.md).
