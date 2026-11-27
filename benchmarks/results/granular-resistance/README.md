# Native sliding, rolling and twisting validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.granular_sds \
  --lmp /path/to/lmp --out /tmp/granular-resistance
python3 -m unittest tests.test_granular_sds -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with GRANULAR enabled.
[results.json](results.json) records 88 cases, 10,808 snapshots and 88
exact native continuations. Pair controls cross Hooke/Hertz,
linear-history/Mindlin sliding, four damping laws and SDS/Marshall twist,
all with SDS rolling, for oblique impacts and dense polydisperse
64-sphere systems. Twenty-four loaded/conveyor plane controls cover all
six orientations and both normal/sliding laws. The native zero damping
law maps to source velocity damping with coefficient zero.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 4.45e-16 |
| Velocities | 6.75e-14 |
| Forces | 1.56e-11 |
| Angular velocities | 3.52e-13 |
| Torques | 7.46e-12 |
| Total kinetic energy | 1.43e-14 |
| Pressure tensor | 1.97e-13 |

No force, torque, kinetic-energy or pressure corrections are applied.
The native stored elastic energy is not compared with the source's zero
contact-energy convention. Source controls use ordinary half-step Verlet;
no synchronized Verlet flag is set. Dense systems remember up to 161
simultaneous contacts and rebuild their neighbor lists every ten steps.

An independent analytic case holds two centers fixed with exactly
opposing external forces, leaving uncapped undamped rolling and twist
springs. Relative spin follows cosine oscillators, with frequencies
6.7082039325 (twist) and 4.3301270189 (each rolling axis).

| dt | Maximum relative-spin error | Maximum mechanical-energy error |
| --- | ---: | ---: |
| .004 | 1.09180e-5 | 7.76541e-7 |
| .002 | 2.72959e-6 | 1.94122e-7 |
| .001 | 6.82388e-7 | 4.85299e-8 |

Both errors decrease by a factor of four when dt halves. Total spin
angular momentum differs by at most 7.64e-17. Tests additionally check
analytic torques/spring energies, friction limits, zero-stiffness limits,
Marshall coefficients, frame projection, rotation and pair-order
invariance, total orbital-plus-spin angular momentum, wall selection,
memory clearing/ownership, mixed classic/modular memory, eight ensembles
and exact deleted-input protocol continuation.

[Equations and source differences](../../../docs/granular-resistance.md)
record torque arms, projection thresholds, twist clipping and the native
finite zero-stiffness extension. Existing sphere checkpoint containers
are reused with model-owned spring row lengths.

All 486 source and installed-wheel tests pass; the standard-library run
passes with 214 NumPy-dependent skips. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Repeating
the complete new benchmark produces identical JSON bytes. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
