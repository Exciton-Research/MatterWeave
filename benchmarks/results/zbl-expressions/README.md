# Screened collision expression validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with LEPTON,
MOLECULE for bonded weights and ASPHERE for sphere thermostat controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.zbl_expression --lmp /path/to/lmp \
  --out /tmp/zbl-expression-results
```

[Results](results.json) retain 31 source controls, 283 source frames and
33 exact continuations. Every source directory contains a portable
`in.run`, particle data and dump; trajectory directories retain thermo
JSON and midpoint checkpoints. No source code is changed.

Eighteen trajectories compare ordinary, charge and sphere formulas in
uniform and typed tables under NVE/NVT/NPT. Typed ordinary/charge controls
use unequal fractional LJ/Coulomb weights. Three further trajectories
check source ordinary energy shifting. Nine static controls verify
metal, real and nano conversions for all three variants. A primitive
one-particle cell is compared with 64 explicit source particles.

| Reduced-unit trajectory observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.89e-15 |
| Velocity | 6.94e-17 |
| Force | 2.07e-14 |
| Potential energy | 6.44e-15 |
| Kinetic energy | 1.22e-17 |
| Pressure component | 2.52e-17 |
| Cell vector | 0 |

Across all unit systems the maximum scaled difference is `2.07e-14`,
using `abs(native-source)/max(1,abs(source))` for each component. Absolute
nano force differences reach `4.37e-11` at substantially larger force
magnitudes. Source physical pressures are converted to energy/volume
using the pinned `nktv2p` factors recorded in each result.

Forty independent 80-digit energy/force calculations agree within
`2.43e-14` relative, including short-range repulsion and long exponential
tails. Drift refinement ratios lie between `4.000007` and `4.000046`.
All 21 source trajectories and 12 additional native sphere bath controls
continue exactly. Native controls include nonzero spins; unit tests verify
all three native shifts using Cartesian and nine affine derivatives.

[Equations, explicit units, source conventions and scope](../../../docs/zbl-expressions.md).
