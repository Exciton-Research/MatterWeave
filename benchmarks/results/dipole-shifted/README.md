# Native shifted-force polar-fluid validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.dipole_shifted --lmp /path/to/lmp \
  --out /tmp/dipole-shifted
python3 -m unittest tests.test_dipole_shifted -v
```

The reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, with DIPOLE.
[results.json](results.json) records twelve 27-body comparisons against
`lj/sf/dipole/sf`: mixed charges/moments, pure dipoles, charge-only
particles, dielectric scaling, full quadratic-shift LJ composition,
typed electrostatic cutoffs/scales, all three LJ mixing rules, and
NVE/NVT/isotropic-NPT trajectories. All three trajectories restart exactly.

| Same-state observable | Maximum absolute difference, reduced units |
| --- | ---: |
| Potential energy | 3.56e-15 |
| Cartesian force | 2.48e-16 |
| Body torque | 7.81e-18 |
| Pressure tensor | 7.81e-18 |

Independent aligned-charge and side/end dipole formulas test the three
distinct switches and radial forces. Cartesian, orientation and all nine
cell-work derivatives are checked numerically. The quadratic LJ energy
and force also match an independent 60-digit calculation, including the
small energy within `1e-8` relative distance of the cutoff. Factored
polynomials preserve that limit without endpoint cancellation.

The optimized homogeneous and typed-mixture LJ array kernels agree with
the scalar implementation. Unit tests cover neighbor skin, completed pair
tables and mixing, special weights, charge removal, cutoff limits,
scalar/array agreement, every native NPT mode and protocol continuation.
The rigid-body setup regression compares Python-list and array angular
momenta with the new model and existing truncated/Ewald dipoles. All
63 archived pressure checkpoints (252 snapshots) retain identical results.
All 379 source and installed-wheel tests pass. The minimal-dependency
suite passes with 170 array-dependent skips, and all eleven older
checkpoint-format compatibility cases continue exactly.

The NPT trajectory retains a `3.15e-7` maximum cell-vector offset from
the reference's full-temperature MTK piston convention. Moment integration
also differs between the reference dipole DLM and native quaternion
splitting. Same-state checks separate those integration differences from
the force law. [Equations, source references and scope](../../../docs/dipole-shifted.md).

These short trajectories validate implementation and integration on the
stated systems; they do not establish material stability or the physical
accuracy of an arbitrary parameter fit. The engine does not require
LAMMPS at runtime. Parent source checks pass; the documentation check
cannot complete without Doxygen in this environment.
