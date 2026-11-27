# Native JKR tensile contact validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.jkr \
  --lmp /path/to/lmp --out /tmp/jkr
python3 -m unittest tests.test_jkr -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with GRANULAR enabled.
[results.json](results.json) records 46 dynamic cases, 5,606 snapshots and
46 exact native continuations. Pair cases cross two surface energies,
linear-history/Mindlin sliding and four damping laws for oblique impacts
and dense polydisperse 64-sphere systems, with rolling and Marshall twist.
Twelve plane controls cover all orientations and both sliding laws.
Two additional free-separation runs cover complete tensile bridge pull-off.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 4.45e-16 |
| Velocities | 1.75e-15 |
| Forces | 1.84e-13 |
| Angular velocities | 2.67e-15 |
| Torques | 1.43e-14 |
| Total kinetic energy | 1.34e-15 |
| Pressure tensor | 2.05e-14 |

No force, torque, kinetic or pressure corrections are applied. The native
scaled monotone radius solve is compared with the source closed radical.
Stored branch energy is checked independently; the source reports zero
contact potential energy.

Sixteen static loading/unloading/recontact cycles span two moduli,
Poisson ratios, surface energies and radius pairs. Their 256 states verify
inactive fresh gaps, strict overlap formation, retained zero-overlap and
negative-overlap contacts, maximum-tensile-force detachment, inactive
approach after detachment, and recontact. The largest force difference is
3.11e-15; the largest implicit-overlap residual is 6.94e-17. Exact source
contact-state agreement is required for every sample.

Tests independently check branch equations and scaling, pull-off force,
equilibrium, force-energy derivatives and pressure work, plus exact
NVE/NVT/transverse-NPT restart from a separated tensile bridge through
future detachment. Deleted-input protocol continuation also preserves a
bridge with all spring values zero. [Equations and source conventions](../../../docs/jkr-contacts.md)
explain the source pull-off threshold and branch-energy jumps.

All 498 source and installed-wheel tests pass; the standard-library run
passes with 218 NumPy-dependent skips. The prior 68-case material contact
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
