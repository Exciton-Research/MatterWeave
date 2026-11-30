# Primitive Gay-Berne and CHARMM LJ validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.extended_images --lmp /path/to/lmp --out /tmp/extended-images
python3 -m unittest tests.test_extended_images -v
```

The reference is serial LAMMPS with ASPHERE and MOLECULE enabled, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The benchmark records one/two-particle orthogonal/tilted cells with multiple
periodic images. It retains raw Gay-Berne rotor trajectory differences and
checks same-state energy, force and torque separately. Every midpoint
checkpoint must continue exactly.

[results.json](results.json) contains eight comparisons and 56 snapshots,
with eight exact continuations. Maximum raw differences are 1.12e-16 in
position, 1.22e-17 in force, 1.52e-18 in energy, 2.28e-18 in pressure and
5.76e-19 in torque. Same-state energy, force and torque differences are
below 1.31e-18, 7.38e-18 and 4.75e-19, respectively.

Independent tests check spherical Gay-Berne reduction to LJ, zero
self-image center force, body torque derivatives, all center-cell strain
derivatives, translated molecular exclusions and exact NVE/NVT/selected-shear
pressure continuation. [Counting and scope](../../../docs/extended-images.md).
