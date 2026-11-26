# Class II force-field validation

Python 3.14.4, NumPy 2.5.5; reference LAMMPS 22 Jul 2025 Update 4.
[Raw measurements](results.json)

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.class2_molecules --lmp /path/to/lmp --out class2-results
python3 -m unittest tests.test_class2 -v
```

The benchmark runs 14 comparisons, totaling 538 frames. Molecular cases
contain eight four-atom molecules with unequal masses, two molecular
types, asymmetric cross coefficients and a tilted cell. Main and all
cross terms are nonzero. Additional four-particle cases deliberately
place unlike pairs between the three mixed cutoff radii; all three
cutoff rules then produce distinct energies.

| Coverage | Largest position difference | Largest force difference | Largest energy difference |
| --- | ---: | ---: | ---: |
| Each bonded family separately | 3.55e-15 | 2.35e-14 | 4.45e-15 |
| All bonded families together | 3.55e-15 | 3.62e-14 | 2.67e-15 |
| 9-6 LJ, mixing, explicit cross pair and energy shifting | 3.55e-15 | 3.56e-14 | 3.56e-15 |
| 9-6 LJ plus cut Coulomb | 3.55e-15 | 3.54e-14 | 3.55e-15 |
| 9-6 LJ plus direct Ewald | 3.55e-15 | 9.44e-10 | 2.14e-9 |

The Ewald difference is expected from the reference's approximate/table
real-space erfc evaluation; the native solver uses `math.erfc`. The
reference source is `src/CLASS2/pair_lj_class2_coul_long.cpp`. The check
uses explicit alpha=0.4, real cutoff=3.5 and reciprocal range 8. It
compares those finite convergence settings, without claiming convergence
to the infinite Ewald sum. Its pressure difference is 2.27e-12.
Other cases agree to floating-point roundoff, including all six pressure
components. Separate LJ and Coulomb 1-4 weights are 0.5 and 0.7.

Every case passes exact midpoint restart for positions, velocities,
forces and pressure. Import checks read every bonded main/cross section,
both Pair Coeffs and PairIJ Coeffs, and charged force fields from LAMMPS
data, then compare against explicitly constructed native models.

Independent analytic checks use a stretched quartic bond with energy
0.0728 and restoring force 0.696, and the 9-6 pair minimum at r=sigma.
All measured analytic errors are below 1e-14. Unit tests additionally
verify a planar threefold improper's hand-calculated forces, every
Cartesian gradient, all six strain derivatives, isolated cross families,
second-order NVE energy convergence, periodic bond paths, arbitrary
particle IDs, CLI continuation and exact changing-cell NPT restart.

[Equations, coefficient conventions and supported scope](../../../docs/class2.md)
