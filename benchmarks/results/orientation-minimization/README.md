# Position and quaternion minimization

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.orientation_minimization --lmp /path/to/lmp --out /tmp/rotor-minima
python3 -m unittest tests.test_orientation_minimization -v
```

[results.json](results.json) records nine analytic uniform-field minima:
scales .3/1/2 and three field directions. Every case reaches generalized
force norm below 1e-8. Maximum energy error against `-|mu|*|E|` is 5.00e-16.
At the relaxed states, unchanged LAMMPS field energy differs by at most
5.56e-17; recorded force/torque differences are exactly zero. The source is
serial LAMMPS 13 Nov 2026, revision `06428256f980b63d014d81b9ad973a6141976a1b`.

The analytic minimum is primary. Source is evaluated at completed native
states; ordinary source Cartesian minimization is not represented as
orientation relaxation. Tests additionally cover joint bond/orientation
relaxation, step bounds, state invariants and exact continuation of a
minimization/MD protocol after deleting input.
[Method](../../../docs/orientation-minimization.md).
