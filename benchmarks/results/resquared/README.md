# Integrated RE-squared validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.resquared --lmp /path/to/lmp --out /tmp/resquared
python3 -m unittest tests.test_resquared -v
```

[results.json](results.json) records 15 comparisons and 135 frames against
unchanged serial LAMMPS ASPHERE, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
Triaxial, integrated spherical, monotype, primitive-image and self-image
systems each run NVE, NVT and NPT. All 15 native midpoint continuations
are exact.

Maximum same-state differences are 1.81e-16 in energy, 7.36e-16 in force
and 9.72e-17 in torque. Raw NPT trajectories retain the existing
nonsymmetric-virial and shear-splitting differences: maxima are 4.46e-9
in position, 2.75e-10 in force, 6.58e-11 in energy, 4.54e-11 in torque
and 7.57e-12 in pressure. Raw NVE/NVT controls agree to roundoff.

An independent equal-sphere integrated energy formula has exactly zero
energy error in the recorded control. Tests also verify its radial force
and all Cartesian, orientation and center-cell energy derivatives.
For dt .004/.002/.001, NVE energy drift is 1.79e-11/4.48e-12/1.12e-12;
extended NPT drift is 3.63e-9/9.07e-10/2.27e-10, confirming second order.
Zero-size LJ solvent is not represented as a finite integrated body.
[Equations and State scope](../../../docs/resquared.md).
