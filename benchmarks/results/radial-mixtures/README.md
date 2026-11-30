# Typed radial pair source controls

Reproduce from the package root with NumPy and serial LAMMPS including
KSPACE, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/radial_mixtures.py --lmp /path/to/lmp --out /tmp/mw-radial-mixtures
```

`results.json` retains 42 controls (462 frames), six energy refinements
and 54 exact NVE/NVT/NPT continuations. Source directories contain data,
scripts and complete trajectory dumps. Ordinary family directories also
retain final source-written PairIJ coefficient/state files. NPZ files
embed continued native state and nested pair parameters.

Morse, Buckingham, Born, Yukawa and soft typed tables, hybrid assignments,
Born/Ewald and primitive images are compared with individual cutoffs and
both source shifts. Ordinary radial trajectory force/energy differences
are below 1.03e-14/3.56e-15. Source-written coefficients reproduce the
specified radial energies exactly. Independent direct energy/force sums
differ by at most 1.78e-15/8.89e-16.

Raw Born/Ewald force/energy differences reach 1.15e-7/5.36e-7, from source
erfc/Gaussian approximations. Independently accounted residuals are below
7.88e-15/9.16e-15; raw differences remain present. Reciprocal kmax=16
separates these from cubic/spherical truncation error. Energy-refinement
ratios span 3.99839 to 4.00012.
[Equations, imports and supported scope](../../../docs/radial-mixtures.md)
