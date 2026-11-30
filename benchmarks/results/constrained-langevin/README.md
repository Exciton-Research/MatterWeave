# Constrained Langevin validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.constraint_langevin --lmp /path/to/lmp --out /tmp/constrained-langevin
python3 -m unittest tests.test_constraint_langevin -v
```

[results.json](results.json) records eight matched zero-temperature RATTLE
dimers against serial LAMMPS with RIGID, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026). The 248 frames
differ by at most 1.34e-15 in position, 1.12e-16 in velocity, 4.74e-9 in
source constraint force and 9.26e-12 in pressure. SHAKE force subtraction
amplifies coordinate roundoff by `1/dt^2`; each case records its explicit
roundoff bound. All eight checkpoint continuations are exact. Halving the
timestep approaches the independent continuous exponential-drag solution.

A separate 64-dimer bath has 320 unconstrained velocity degrees of freedom.
Its 1001 post-equilibration samples give mean temperature .519646 for a .5
target, within the conservative correlated-sample standard error .0125.
Maximum distance error is 4.99e-13 and tangent-velocity error 5.56e-16.
This statistical check does not match random draws between engines.
[Force ordering and scope](../../../docs/constrained-langevin.md).
