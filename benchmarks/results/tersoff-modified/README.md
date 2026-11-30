# Modified Tersoff validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.tersoff_modified --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/tersoff-modified
python3 -m unittest tests.test_tersoff_modified -v
```

[results.json](results.json) contains 20 controls and 74 snapshots through
unchanged serial LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026, with MANYBODY. Hashes identify the distributed Si MOD,
Si MOD-C and GaN short-range fits. The last is checked as a component,
without claiming a complete ionic-covalent GaN force field.

All three run static/NVE/NVT/selected-axis NPT with explicit metal-unit
conversion and aliased atom types. Si dimers additionally sample the
modified cutoff region and zero outside its support. Nine dynamic
continuations are exact; eleven other checks are snapshot round trips.

Maximum absolute differences are 2.23e-15 in position, 1.60e-12 in force,
8.25e-13 in energy, 7.81e-18 in kinetic energy, 3.78e-15 in pressure
and zero in cell entries. Independent directed-energy sums agree within
4.45e-16. At fixed duration .08, halving the timestep reduces both
NVE and extended-NPT energy drift by four.

Tests check all Cartesian/cell derivatives for m=1 and m=3,
independent geometry/energy, MOD-C force and work effects, both file
layouts, unused angular fields, validation and exact embedded continuation.
[Equations, conventions and scope](../../../docs/tersoff-modified.md).
