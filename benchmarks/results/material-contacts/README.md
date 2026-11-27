# Native material and restitution contact validation

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python3 -m benchmarks.material_contacts \
  --lmp /path/to/lmp --out /tmp/material-contacts
python3 -m unittest tests.test_material_contacts -v
```

The unmodified reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with GRANULAR enabled.
[results.json](results.json) records 68 cases, 54,628 snapshots and 68
exact native continuations. Thirty-two pair controls cross Hertz material/
DMT, linear-history/Mindlin sliding and four damping laws for oblique
impacts and dense polydisperse 64-sphere systems, with rolling and Marshall
twisting. Twenty-four plane controls cover all six orientations, both
material laws and both sliding laws. Twelve complete head-on collision
controls cross Hooke/Hertz, Tsuji/coefficient-restitution damping and
requested restitution .2/.6/.9.

| Observable | Maximum absolute difference (reduced units) |
| --- | ---: |
| Positions | 4.45e-16 |
| Velocities | 1.99e-14 |
| Forces | 1.12e-11 |
| Angular velocities | 1.05e-13 |
| Torques | 5.31e-12 |
| Total kinetic energy | 2.45e-15 |
| Pressure tensor | 9.67e-14 |

No force/torque/kinetic/pressure corrections are applied. Material source
parameters are the same Young modulus and Poisson ratio; both pair and
plane use its identical-material compliance. Stored native elastic energy
is checked independently, rather than matched to the source's zero.

Forty-eight analytic DMT equilibria span E=100/1000, nu=-.2/.25/.45,
surface energy .01/.2 and unequal sphere radii. Maximum zero-load force
error is 6.44e-15; analytic well depths match to roundoff. Unit tests check
the force-energy derivative, pressure virial and adhesive friction capacity
at zero net normal force. There is no force outside geometric overlap.

Collision restitution is recorded at dt .001/.0005/.00025. With coefficient-
restitution damping, the largest requested-value error at the finest step
is 8.15e-4 (Hooke); Hertz errors are at most 1.82e-4. Hooke also agrees with
its independent damped-oscillator solution. Tsuji's fit reproduces the
source, including its different actual Hooke restitution and small e=1
residual damping. Native e=0 uses the finite analytic coefficient limit;
this endpoint is tested independently because the source evaluates log(0).

[Equations and conventions](../../../docs/material-contacts.md) describe
material compliance, adhesive friction limits and source differences.
Tests also check finite parameter limits, eight material/bath combinations
with restart before future contact formation, embedded material parameters,
top-level exclusions and deleted-input continuation.

All 492 source and installed-wheel tests pass; the standard-library run
passes with 216 NumPy-dependent skips. The prior 88-case modular contact
benchmark retains identical JSON bytes. Eleven historical checkpoint
formats and 63 archived pressure continuations remain exact. Parent source
checks pass; documentation checking remains blocked by absent Doxygen.
