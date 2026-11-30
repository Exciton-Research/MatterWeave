# Explicit periodic molecular topology

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.lifted_image_exclusions --lmp /path/to/lmp --out /tmp/lifted-image-exclusions
python3 -m unittest tests.test_lifted_image_exclusions -v
```

[results.json](results.json) records 20 comparisons and 100 snapshots of
primitive two-site graphs against explicitly bonded 7x3x3 source supercells
(126 atoms). Single edges and winding chains use orthogonal/tilted cells,
with fractional LJ/Coulomb factors. The unchanged reference is serial
LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`, 13 Nov 2026.
All 20 midpoint continuations are exact.

The 16 finite-pair controls (LJ, Morse, Coulomb and Debye) differ by at most
5.56e-16 in position, 6.94e-16 in force, 5.39e-15 in energy per primary
cell and 3.89e-16 in pressure. Four Ewald controls retain raw source erfc
polynomial/rounded Gaussian differences: 2.88e-8 in force and 7.48e-8 in
energy per cell. Independently evaluated analytic kernel corrections give
same-state errors below 1.55e-15 in energy, 6.02e-16 in force and 1.98e-16
in pressure. No topology correction is applied to source results.

An independent one-site chain has energy error 2.65e-23, work error
2.12e-22 and exactly zero center force. Native tests also check dipole
torques, self images, meshes, excluded copies outside the cutoff,
variational charge response, force/cell derivatives, coordinate relabeling
and input-independent protocol continuation.
[Conventions](../../../docs/lifted-image-exclusions.md).
