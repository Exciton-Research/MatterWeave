# Periodic dihedral table validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dihedral_tables --lmp /path/to/lmp --out /tmp/dihedral-table-results
```

[Results](results.json) retain 78 matched controls, 366 source frames and
72 exact native continuations. Each retains its data, table, source deck,
dump, raw thermo and independent energy offsets. Dynamic cases retain
midpoint checkpoints. Thirteen additional decks audit energy derivatives
and explicit mean-force projection.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Force | 1.04e-14 |
| Conservative potential energy | 3.45e-15 |
| Pressure tensor | 1.41e-18 |

Conservative energies subtract an independently reconstructed offset from
raw source energy. The maximum raw offset is `.256845`. Source energies
are independently reconstructed to `3.45e-15`. `NOF` spline controls use
the source energy directly. Forces and pressure are uncorrected; native
removes roundoff mean torques of approximately `1e-17` in other modes.

Both modes use nonuniform periodic file knots and runtime counts 5/11,
supplied forces/`NOF`, NVE/NVT/NPT, seam scans, degrees/radians, reversal
and winding. Forty-eight native point/sphere/body ensembles include
Langevin. All modes have NVE drift ratios approaching four. Independent
75-digit dense cyclic solves and exact cubic-force quadrature verify 136
coordinates, with maximum error `2.78e-16`.

Work audits show independent source energy/force interpolation. Native
energy derivatives agree with force to `2.0e-11` or better in all four
modes. The `NOF` linear source force `-.22153279603` differs from its raw
negative energy derivative `-.33401122509`. `NOF` spline agrees directly.

A source table with constant torque `.2` and constant energy is accepted
by the source but has nonzero cycle work `1.25663706144`. Native loading
fails unless `project_mean=true` explicitly removes the mean torque. That
audit then has constant native energy and zero force. Source files and
outputs remain unchanged. See [domain and units](../../../docs/dihedral-tables.md).
