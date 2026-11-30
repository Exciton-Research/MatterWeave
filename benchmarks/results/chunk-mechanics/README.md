# Chunk mechanical validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_mechanics \
  --lmp /path/to/lmp --out benchmarks/results/chunk-mechanics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and separate spin conventions](../../../docs/chunk-mechanics.md).

[results.json](results.json) retains 229 matched controls and 459 static
source frames, three separate source audits, eight independent checks and
twelve exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 1.666e-15. Raw data, decks, screens, owner-torque probes
and native/source results remain available.

Controls simultaneously compare count, mass, COM, VCM, finite inertia,
finite angular momentum, orbital omega, gyration radius and tensor, net
force and orbital torque. Four particle shapes, groups, label zero, gaps,
empty chunks, orthogonal/tilted/unwrapped cells, wrapped centers and two
dimensions are covered. Prescribed owner forces are applied by source
fix addforce. A dipolar hybrid sphere case has nonzero owner torque from
fix efield, verified by a direct dump; chunk torque excludes it. Explicit
diameter and mass settings retain its actual matched finite geometry.

Independent 100-digit point moments have largest absolute error 8.882e-16,
one ULP for the largest tested inertia component. Their scaled errors are
below 3e-16. Trace identities relate inertia to gyration, and closed
rotating line chunks verify angular velocity, radius and force couples.

Nearly collinear audits retain source omega/chunk's dimensional determinant
branch at length scales .1, 1 and 10. Source angular branch predictions
agree within 2.1e-14. Native relative inertia rank consistently retains the
thin-axis mode. The source inertia and angular-momentum computes include
finite shape/spin, while source omega independently uses orbital moments.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations compare all
mechanical records exactly, including both rotation/spin choices and
supplied evaluated forces. These observations do not change the underlying
trajectories, their forces or their thermostat streams.
