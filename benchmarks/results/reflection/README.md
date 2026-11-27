# Native hard reflection validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.reflection \
  --lmp /path/to/lmp --out /tmp/reflection
python3 -m unittest tests.test_reflection -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
[results.json](results.json) records 42 trajectories, 284 snapshots and
42 exact continuations. Cases cover all faces, selection, corners,
source face-order behavior for large overshoot, NVE/NVT/coupled xy NPT,
and four 256-particle LJ fluid runs. Other interacting runs use Morse.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 7.11e-15 |
| Velocities | 1.14e-12 |
| Forces | 1.25e-13 |
| Potential energy | 4.44e-12 |
| Kinetic energy | 1.29e-12 |
| Pressure tensor | 3.42e-14 |
| Box lengths | 0 (identical) |

No force, energy or pressure corrections are applied. Reflection occurs
after drift before the new force evaluation. Independent thermo computes
measure completed velocities; partial-axis MTK is off to match the source
equations. No continuous wall energy/virial is assigned, as in the source.

Fold-mode reference comparisons have at most one crossing per paired
interval. Its multiple crossings are checked independently against an
analytic triangular-wave free billiard: maximum position error 2.45e-14
over 101 snapshots, with zero kinetic-energy error. Single mode visits
each supplied face once. Both large-overshoot face orders are retained
and match the source, including the order which leaves a center beyond
a previously visited face.

An independent sweep over 37 accelerated collision phases measures the
primitive splitting energy error. RMS errors for dt .004, .002, .001 are
9.61465e-5, 4.95270e-5, 2.45278e-5, consistent with first-order collision
error. A doubled-interval fold fixes geometric multiple crossings; it does
not make smooth-force collision integration event driven.

Tests cover exact specular velocities and kinetic energy, source ordering,
fold endpoints, pure zero-step evaluation, geometry/selection validation,
rejected RATTLE/minimization, scalar/array force composition, free billiards,
point/sphere/ellipsoid ensembles, pressure restart and deleted-input
protocol continuation. Sphere and ellipsoid reflection acts on centers
and preserves angular state.

All 474 source and installed-wheel tests pass; the standard-library run
passes with 210 NumPy-dependent skips. The previous 441-case moving-region
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
