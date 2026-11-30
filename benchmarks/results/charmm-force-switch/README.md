# CHARMM force-switch validation and source-energy audit

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with MOLECULE
and KSPACE packages:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.charmm_force_switch --lmp /path/to/lmp \
  --out /tmp/charmm-force-switch-results
```

[Results](results.json) retain 36 matched dynamics controls, three
source-energy probes, 759 source frames and 60 exact continuations.
Each dynamics directory contains a relative `in.run`, complete data,
atom dump, raw thermodynamic JSON, independently calculated energy
corrections and a native checkpoint. Copied directories run independently.

## Source-energy convention

The three decks in `source-energy-audit` use an unchanged source with
`epsilon=.4`, `sigma=1.2`, inner cutoff `2` and outer cutoff `3`.
At separation `2.3`, its force is `-0.0674353553084`; the central
derivative of its reported energy is `-0.0627591434621`. Their difference
is `0.00467621184624` at derivative spacing `1e-5`.

Native LJ energy integrates the source force and vanishes at the outer
edge. The benchmark independently integrates that force with 64-point
Gauss-Legendre quadrature, then compares native energy with the corrected
source energy. Raw energy differences remain in the results; the largest
short-range raw difference is `0.0150541`. This comparison does not claim
agreement with raw source `pe`.

## Source trajectories

Charged/uncharged pairs cross both LJ boundaries. Molecular controls
cover arithmetic/geometric/sixth-power mixing, weighted proper torsions,
1-4 separations beyond the ordinary cutoff, independent molecular weights
and NVE/NVT/NPT under cut or long-range electrostatics.

| Observable | Short-range maximum | Long-range raw maximum |
| --- | ---: | ---: |
| Position | 8.89e-15 | 2.21e-11 |
| Velocity | 2.09e-16 | 1.66e-9 |
| Force | 2.85e-14 | 1.67e-7 |
| Corrected potential energy | 3.56e-15 | 1.80e-12 |
| Kinetic energy | 9.03e-17 | 1.57e-10 |
| Pressure component | 1.05e-17 | 3.21e-11 |
| Cell vector | 0 | 4.83e-11 |

The long-range source uses the five-coefficient `erfc` approximation in
`src/ewald_const.h`. Native Ewald uses the library function. Independently
subtracting that known real-space difference reduces the force discrepancy
to `7.78e-12`. The raw dynamics differences above remain visible. Energy
correction JSON records the LJ convention and source `erfc` approximation
separately. No source implementation is modified.

## Independent checks and continuation

An 80-digit dimensional force integral agrees with native energies within
`1.39e-16`, including a switching width `.0001`. Conservative NVE energy
refinement ratios are `3.99904/3.99938` with shifted Coulomb and
`3.99993/3.99919` with Ewald as the timestep halves from `.004` to `.001`.

All 36 matched trajectories save and exactly continue their state.
Twenty-four further point/sphere/ellipsoid controls cover four baths
with cut and long-range electrostatics. Restart checks every position,
velocity, force, charge, spin, energy, bath variable, pressure and cell.

The [feature documentation](../../../docs/charmm-force-switch.md) records
the conservative energy choice, source 1-4 rules, coefficient import,
CHARMM charge conversion, image support and source references. These
controls validate the implementation, not a material parameter fit.
