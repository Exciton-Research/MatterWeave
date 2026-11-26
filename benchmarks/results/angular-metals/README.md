# Native ADP nickel and Al-Cu

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements, potential SHA-256 hashes and environment](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.angular_metals --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out adp-results
python3 -m unittest tests.test_adp tests.test_eam -v
```

Every case has 256 atoms with deterministic perturbed FCC coordinates.
Nickel and mixed Al-Cu each run 31 NVE frames at 0.0002 ps; other cases
check static forces and thermodynamics. Native masses use the reference
metal conversion `1 amu = 1.0364269e-4 eV*ps^2/Angstrom^2`, and reference
pressure in bar is divided by `1.6021765e6`. No fitted energy offset or
force correction is used.

| Case | Frames | Largest force difference, eV/Angstrom | Largest energy difference, eV | Exact midpoint restart |
| --- | ---: | ---: | ---: | --- |
| Nickel | 31 | 1.09e-14 | 1.37e-12 | Yes |
| Al-Cu | 31 | 4.98e-12 | 6.34e-11 | Yes |
| Triclinic Al-Cu | 1 | 3.13e-12 | 3.53e-11 | -- |
| Aluminum mapping | 1 | 3.72e-12 | 3.19e-11 | -- |
| Copper mapping | 1 | 5.13e-15 | 1.48e-12 | -- |

Largest trajectory position difference is 3.34e-15 Angstrom; triclinic
coordinate conversion differs by at most 1.07e-14 Angstrom. All six pressure
components are compared. Native angular energies are 0.159 eV for nickel
and 14.27 eV for the alloy, so the angular terms are active in these checks.
Pure Al/Cu angular tables in this alloy file contribute zero as expected.

The exact constant-table dimer gives energy/force errors below 1.7e-16.
Central differences of real imported total energies have maximum force
error 5.40e-7 eV/Angstrom, including cancellation in differentiating a
256-atom total. Unit tests check gradients and all six strain derivatives
on a smaller independent analytic model as well.

Peak NVE energy changes per atom over the measured interval are
3.60e-8 eV (nickel) and 8.68e-7 eV (Al-Cu). These finite-step observations
are not claims about long-time accuracy or the validity of a material fit.
Median complete energy/force/virial evaluations are 0.237 s for nickel,
0.240 s for the alloy and 0.392 s for the triclinic alloy on this machine.
These are Python reference-kernel measurements, not LAMMPS throughput claims.

[Equations, input format and intentional numerical differences](../../../docs/angular-metals.md)
