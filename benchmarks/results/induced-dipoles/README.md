# Variational mutual polarization validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.induced_dipoles --lmp /path/to/lmp --out /tmp/induced-dipoles
python3 -m unittest tests.test_induced_dipoles -v
```

[results.json](results.json) records four independently reconstructed
source polarization minima from 179 unchanged fixed-dipole energy probes.
They cover anisotropic response, weighted environments, omission of the
bare charge-charge term and a primitive self-image cell. Source quadratic
coefficients and their positive minimum eigenvalue are recorded, along
with native residuals and both induced solutions. The largest induced
moment difference is 5.12e-17, energy difference 6.25e-17, force
difference 1.08e-16, torque difference 1.83e-17 and corrected pressure
difference 6.78e-20. Raw external-field shear differences are retained.

Twenty-seven source Lepton controls compare the exact analytically
eliminated isotropic charge-dimer energy under NVE/NVT/selected-axis NPT,
with 297 snapshots and exact native midpoint continuations. They sample
three polarizability/dielectric choices and three separations. These
controls establish equivalence of the physical energy functions, without
claiming source AMOEBA parameter-file compatibility. The unchanged serial
source is LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026, with DIPOLE and LEPTON.

Separate anisotropic body NVE/NVT/triclinic-NPT controls at fixed duration
.08 reduce energy drift by four when the timestep is halved. All three
have exact continuations, bringing the dynamic continuation count to 30.
Tests independently check dimer/field/self-image formulas, all Cartesian
and rotational gradients, nine work components, translated exclusions,
zero-field instability rejection, point/body degrees of freedom,
composition, embedded protocols and frame analysis.
[Equations, solver and scope](../../../docs/induced-dipoles.md).
