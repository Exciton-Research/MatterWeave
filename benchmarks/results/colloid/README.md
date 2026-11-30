# Integrated colloid source and volume controls

Reproduce from the package root with NumPy and serial LAMMPS including
COLLOID, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/colloid.py --lmp /path/to/lmp --out /tmp/mw-colloid
```

`results.json` retains 32 source controls (352 frames), five independent
analytic/volume references, five second-order energy refinements and 42
exact NVE/NVT/NPT continuations. Source directories contain the original
data, scripts and complete dumps. NPZ files embed continued model/state.

All three sphere/solvent branches, equal/unequal radii, negative Hamaker A,
both source cutoff choices, triclinic/partial cells and self-image work are
present. Maximum source trajectory force/energy differences are
2.09e-16/3.65e-17. At identical coordinates forces agree within 5.56e-17.

Independent sphere volume integrals use 64/96 Gauss nodes in each radial
and angular direction. Energy/convergence errors are below 2.36e-16/1.51e-16;
force errors from differences of independent integral values are below
2.63e-14. Energy-drift refinement ratios span 3.9895 to 4.0012.
[Equations and supported conventions](../../../docs/colloid.md)
