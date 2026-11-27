# Native multiple-image pair validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.periodic_images \
  --lmp /path/to/lmp --out /tmp/periodic-images
python3 -m unittest tests.test_periodic_images -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with CLASS2 and LEPTON enabled.
[results.json](results.json) records 234 cases, 1,638 snapshots and 234
exact native continuations. Nineteen pair configurations cover LJ energy/
force/quadratic shifts, three typed mixing laws, Class II LJ, Morse,
Buckingham, Yukawa, soft, cut/Debye/DSF Coulomb and both table interpolation
paths. Each runs NVE/NVT in a small orthogonal cell, tilted cell, slab,
wire, tilted slab and one-atom multiple-shell cell. Six selected xy NPT
controls exercise LJ, Morse and DSF in fully and partly periodic cells.

Source standard pair styles provide the ordinary controls. Source Lepton
supplies explicit quadratic/force-shift formulas and the analytic polynomial
underlying each table control (r^2 for squared-distance linear tables,
(r-.7)^2 for conservative Hermite). These table controls check the image
sum against an independent analytic function; they are not a claim that
arbitrary native Hermite tables reproduce source pair/table interpolation.

Excluding DSF's known interior-erfc approximation, maximum absolute
trajectory differences are:

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 6.67e-16 |
| Velocities | 2.73e-13 |
| Forces | 4.09e-14 |
| Potential energy | 1.71e-13 |
| Kinetic energy | 3.61e-14 |
| Pressure tensor | 7.11e-14 |
| Box lengths | 2.23e-16 |
| Tilts | 0 (identical) |

No image-counting correction is applied. Self-image energy and cell virial
are included; native self-image center force is identically zero. The
analytic one-particle nearest-shell LJ control has energy error 1.12e-15,
diagonal virial error 8.89e-16 and exactly zero force.

## DSF source approximation

`pair_coul_dsf.cpp` evaluates interior erfc with the polynomial constants
in `src/ewald_const.h`; cutoff shifts and its self term use exact erfc.
Native uses exact erfc throughout, preserving its force-energy derivative.
The committed records retain raw trajectory differences: maximum energy
7.57e-7, force 3.30e-8, pressure 3.37e-7, velocity 1.62e-11, position
7.24e-14 and box length 1.20e-13.

A separate check at every source snapshot adds the analytic exact-erfc
minus polynomial difference to source pair energy, force and virial,
including the self half lattice. The largest corrected same-state
differences are 1.16e-15 in energy, 6.67e-16 in force and 1.21e-15 in
pressure. This explains the raw discrepancy without changing either
engine or replacing the raw trajectory record. All other models are
gated directly against the unmodified source output.

## Independent checks

Tests compare enumerated neighbors with an independent integer cube in
strongly tilted/partly periodic cells, verify lattice-translation invariance,
and replicate a small cell 4x4x4 into an ordinary minimum-image calculation.
Particle energy gradients and all six affine cell derivatives cover every
supported kernel family. They also check neighbor-cache isolation, rejected
molecular exclusions and charge-provider double counting, 24 point/sphere/
ellipsoid ensemble combinations with exact restart, and deleted-input
protocol continuation. [Equations, scope and cost](../../../docs/periodic-images.md)
describe the image count and candidate limit.

All 504 source and installed-wheel tests pass; the standard-library run
passes with 220 NumPy-dependent skips. The previous 46-case JKR benchmark
retains identical JSON bytes. Eleven historical checkpoint formats and
63 archived pressure continuations remain exact. Parent source checks
pass; documentation checking remains blocked by absent Doxygen.
