# PDB/XYZ import and source dynamics

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.coordinate_import --lmp /path/to/lmp --out /tmp/coordinate-import
python3 -m unittest tests.test_coordinate_files -v
```

[results.json](results.json) records two XYZ frames and two PDB models,
exact imported States, 28 source snapshots and four exact continuations
with coordinate files unavailable. Inputs, explicit run files, hashes and
checkpoints are archived. The illustrative two-ion model has explicit
reduced-unit masses/types/charges, Coulomb forces and a harmonic bond.
PDB CONECT supplies written connectivity; XYZ bonds are supplied explicitly.
No force field is inferred.

Source is unchanged serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Raw position, force, energy
and pressure differences are retained, with a 3e-13 comparison gate.
Tests check multiple models, alternate sites, formal charges, serials,
mappings, metadata, crystal geometry, SCALE, malformed input, topology
expansion and continuation without original files.
[Scope](../../../docs/coordinate-formats.md).
