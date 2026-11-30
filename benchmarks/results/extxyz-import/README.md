# Extended XYZ source controls

Reproduce from the package root with NumPy and a serial LAMMPS build including
EXTRA-DUMP, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/extxyz_import.py --lmp /path/to/lmp --out /tmp/mw-extxyz-import
```

`results.json` records 32 controls, 96 frames, source/analytic errors and 32
exact native continuations. Each source directory contains the original data,
script, full-precision custom dump and eight extended XYZ trajectories. The
top-level NPZ files embed the independently continued imported configurations.

All optional velocity/force/mass combinations are tested in orthogonal,
triclinic, partly periodic and open cells. Full-precision source comparisons
agree within 2.23e-16 in energy and 1.12e-16 in force. Parsed states have
six-significant-digit source rounding: position errors reach 4.57e-6 and
parsed-state force differences 7.37e-6. Parsing exactly matches independent
rounding of custom dump values. Analytic Morse errors are below 5.56e-17.

The original source formatter cannot accept optional-column custom format
lines because its base XYZ initialization checks the four-column format
first. Default formatting is deliberately retained. All raw differences,
including the precision effects, remain in the results.
[Conventions and supported columns](../../../docs/extxyz-import.md)
