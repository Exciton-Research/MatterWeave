# Native ReaxFF validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.reaxff_materials --lmp /path/to/lmp \
  --lammps /path/to/lammps --out /tmp/reaxff-materials
python3 -m unittest tests.test_reaxff -v
```

The reference is serial LAMMPS 13 Nov 2026, revision
`06428256f980b63d014d81b9ad973a6141976a1b`, built with REAXFF.
[results.json](results.json) records all input hashes, conventions, timings
and individual differences. LAMMPS is used only for external validation.

All eleven conventional/low-gradient force fields in `potentials/` load.
The 19 comparisons exercise water, CO, bent CO2, nonplanar ethylene,
hydrogen-bonded water, low-gradient dispersion, and imported CHO, RDX,
iron hydroxide, zinc hydroxide, gold/oxygen and ammonia-borane systems.
The imported systems contain 104, 105 or 960 atoms. Tests cover both fixed
charges and evolving equilibrium charges; trajectories include NVE, NVT
and triclinic NPT. All fourteen trajectory cases restart exactly,
including charges, forces, energy, pressure and bath state.

| Observable | Maximum absolute difference |
| --- | ---: |
| Potential energy | 6.66e-9 kcal/mol |
| Cartesian force | 3.74e-9 kcal/mol/Angstrom |
| Pressure tensor | 5.00e-12 kcal/mol/Angstrom^3 |
| Cell vectors | 8.37e-12 Angstrom |
| Equilibrium charge | 3.58e-13 elementary charge |
| Force versus five-point energy derivative | 2.60e-6 kcal/mol/Angstrom |

The independent constrained quadratic solution for a C/O pair at
6 Angstrom is `q_C=0.08600073679591078`, `q_O=-q_C`; the native solution
agrees to the recorded floating-point precision. Unit tests also exercise
a nonzero total charge, all Cartesian and six strain derivatives, active
penalty/conjugation/torsion/hydrogen-bond terms, null mappings, scalar/array
agreement, minimization, coefficient/control-file errors, and restart after
deleting both input files. A regression check verifies that completed
calculations release their derivative graphs without waiting for cyclic
garbage collection.

The 960-atom gold/oxygen three-frame native trajectory took 20.50 s in this
environment; the imported 104/105-atom three-frame trajectories took
0.17-0.71 s. These are single-process Python reference-kernel observations.
Dense coordination can require substantial derivative-graph memory. Short
trajectories validate implementation and integration, rather than chemical
stability or the physical accuracy of a force-field fit.

Reference `tabulate 0` compares the exact radial formulas. The reference
QEq input scales chi and eta by `14.4*23.02/332.06371`, leaving the force
field and energy unchanged, because its separately rounded charge-solver
and pair-energy constants otherwise define slightly different minima.
The native solver minimizes the actual reported energy. Fixed-charge
comparisons require no rescaling. This difference and all energy, mass,
temperature and pressure conversions are documented in the
[feature conventions](../../../docs/reaxff.md).

Validation also passed all 360 source and installed-wheel tests, the
minimal-dependency suite (162 NumPy-dependent skips), eleven older
checkpoint-format compatibility cases, and unchanged continuations from
eleven archived REBO checkpoints. The parent repository's `make check`
passes source checks; its documentation check cannot run because Doxygen
is absent from this environment.
