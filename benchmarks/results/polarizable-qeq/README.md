# Coupled charge and polarization validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.polarizable_qeq --lmp /path/to/lmp --out /tmp/polarizable-qeq
python3 -m unittest tests.test_polarizable_qeq -v
```

[results.json](results.json) records five independently reconstructed full
joint quadratics from 341 unchanged source fixed-dipole energy probes, with
explicit atomic charge and polarization self-energies. They include
anisotropic response, selected charged groups, weighted environments,
omission of the bare charge-charge term and primitive all-image cells.
The source reconstruction solves all charge and moment variables
simultaneously; native code independently eliminates dipoles using
analytic charge-response columns. Positive eigenvalues, full solutions
and both native residuals are recorded.

Maximum differences are 4.17e-17 in charge, 3.43e-17 in induced moment,
4.95e-17 in energy, 7.64e-17 in force, 1.13e-17 in torque and 4.75e-20
in corrected pressure. Raw external-field shear differences are retained.

Twenty-seven source Lepton dynamics controls use the exact jointly
eliminated dimer energy under NVE/NVT/selected-axis NPT. Three choices of
polarizability/hardness and three separations give 297 snapshots and
27 exact midpoint continuations. Charge and induced-moment formulas
are checked independently at each source coordinate snapshot.

Separate body NVE/NVT/triclinic-NPT controls halve the timestep at fixed
duration .08 and reduce relaxed energy drift by four. They add three
exact continuations, bringing the count to 30. The unchanged serial
source is revision `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026, with DIPOLE and LEPTON. These are energy-functional
controls rather than fitted AMOEBA or reactive force-field comparisons.

Tests check closed-form joint dimers, all Cartesian/rotational and nine
work derivatives, fixed charge groups, zero-polarizability QEq limits,
translated image graphs, deleted charge files and exact body protocol
restart. A zero-field test rejects joint instability even when the
separate charge and induced-dipole quadratics are both stable.
[Equations, dense solve and scope](../../../docs/polarizable-qeq.md).
