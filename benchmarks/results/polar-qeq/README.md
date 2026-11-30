# Variational charge/permanent-dipole coupling

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.polar_qeq --lmp /path/to/lmp --out /tmp/polar-qeq
python3 -m unittest tests.test_polar_qeq -v
```

[results.json](results.json) records eight comparisons against unchanged
serial LAMMPS, revision `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. The reference neutral-charge minimum is reconstructed from
three fixed-charge polar energies and the same atomic chi/eta energy,
independently of the native projected solver. Direct and analytic FFT
models cover periodic/slab cells and fractional molecular exclusions.

Raw charge differences are below 2.22e-9, energy 9.80e-9, force 1.35e-8
and torque 4.43e-9. Independently correcting the source erfc approximation
gives charge errors below 3.36e-13; corrected energy/force/torque errors
are below 2.58e-11, 3.21e-10 and 4.24e-11. Raw slab pressure differs by
up to 2.78e-5 because native includes conservative dipolar slab cell work.
Native finite differences independently validate that work convention.

All eight six-step rotating trajectories continue exactly from midpoint
checkpoints. Tests also cover initial-frame restart, NVT/NPT, mixed-only
response, charge gradients, relaxed forces and torques, allowed slab-cell
strains and FFT convergence. An independent bare-exclusion formula checks
the induced charge shift to floating-point roundoff.
[Equations and scope](../../../docs/polar-qeq.md).
