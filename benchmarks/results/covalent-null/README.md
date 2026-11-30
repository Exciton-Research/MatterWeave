# Ignored covalent atom types

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.covalent_null --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/covalent-null
python3 -m unittest tests.test_covalent_null -v
```

[results.json](results.json) records 20 source controls and 110 snapshots
for SW, Tersoff, Tersoff/ZBL, MOD and MOD-C. Each has active aliases and
an ignored type overlapping an active center. Static/NVE/NVT/selected-axis
NPT use the same physical particles and global degrees of freedom in
both engines. Source ignored pairs use a zero overlay. Fifteen native
dynamic continuations are exact; five checks are snapshot round trips.
The unchanged serial source is revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with MANYBODY.

Tests independently delete the ignored particle and require identical
active energy, forces and work, check zero ignored force and free drift,
reject all-NULL mappings and verify exact pressure restart.
[Behavior and mapping conventions](../../../docs/covalent-null.md).
