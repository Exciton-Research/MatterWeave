# Joint reactive charge and dipole controls

Reproduce from the package root with NumPy and serial LAMMPS including
MANYBODY/REAXFF, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/reactive_polarization.py --lmp /path/to/lmp \
  --potentials benchmarks/results/reactive-polarization --out /tmp/mw-reactive-polar
```

Unchanged published files have SHA256:

- `ffield.comb`: `45c08614b7b2f54ea1ac04209402d120e487b55910656ff17ad464b540f97d8b`
- `ffield.reax.cho`: `c5240c07e664dde5626fcdb740be1bdbe5e7e34d919902603db0bf962fea9aee`

Twelve controls use neutral/charged COMB oxides and ReaxFF water/bent
carbon dioxide. Source baseline inputs/dumps are retained. Individual
energies from 804 source minimum-search samples and 720 derivative
probes are stored in JSON; the driver regenerates their source inputs.
Thirty-six NPZ files embed exact NVE/NVT/NPT continuations.

LAMMPS supplies reactive energy at prescribed charges. An independent
NumPy Cartesian polarization matrix supplies the added mutual dipole
energy. Golden energy-only searches then determine reference charge
minima. This explicitly tests the specified mathematical sum, without
assuming the published fits include the added polarizabilities or that
LAMMPS supplies the same joint solver.

Maximum charge/energy differences at the independent minima are
`2.30e-8` / `1.88e-12`; independent moment differences are `1.39e-17`.
COMB's known electrostatic table correction is reported separately.
Raw reactive energy/force differences reach `9.42e-3` / `0.974`;
accounted combined energies agree within `1.88e-12`. Independent
derivatives of source energy plus dense polarization agree with native
relaxed forces/work within `1.07e-7` / `6.52e-8`. Twelve integration
refinements have ratios `3.98621` through `4.10279` when halving dt.

[Combined functional, units and supported scope](../../../docs/reactive-polarization.md)
