# Shifted covalent radial functions

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.shifted_tersoff --lmp /path/to/lmp \
  --potentials /path/to/lammps/potentials --out /tmp/shifted-tersoff
python3 -m unittest tests.test_shifted_tersoff -v
```

[results.json](results.json) records 50 controls and 230 snapshots through
unchanged serial LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026, with MANYBODY. Both shift signs run on SiC Tersoff,
SiC Tersoff/ZBL, Si MOD, Si MOD-C and GaN short-range fits.
Active aliases and an overlapping ignored type are present in every
control. Negative shifts extend radial support; positive shifts reduce it.
Dedicated outer-support pairs check both changes.

Thirty dynamic native continuations under NVE/NVT/selected-axis NPT
are exact; twenty checks are snapshot round trips. Maximum absolute
differences are 3.11e-15 in position, 1.06e-12 in force, 3.70e-13 in
energy, 3.04e-18 in kinetic energy, 1.09e-15 in pressure and zero in
cell entries. Metal-unit conversions match the Tersoff/ZBL runner.
Source shifts fit inside the source neighbor skin; native searches
always cover the complete analytic shifted range.

Independent controls compare shifted dimers against unshifted radial
energies/forces at the translated distance and require work about the
actual radius. All Cartesian/cell derivatives, exact zero-shift behavior,
nested file resolution, deletion of original files and protocol pressure
restart are checked. The shared evaluator retains exact energy/force/work
equality with Git HEAD on 600 original SW/Tersoff configurations and all
eleven historical checkpoint continuations remain exact.
[Geometry, representation and scope](../../../docs/shifted-tersoff.md).
