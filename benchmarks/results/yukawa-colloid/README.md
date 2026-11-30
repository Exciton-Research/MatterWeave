# Surface screening and composed DLVO controls

Reproduce from the package root with NumPy and serial LAMMPS including
COLLOID, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/yukawa_colloid.py --lmp /path/to/lmp --out /tmp/mw-yukawa-colloid
```

`results.json` retains 26 source controls (286 frames), 15 analytic pair
and small-screening cases, five energy refinements and 36 exact native
NVE/NVT/NPT continuations. Source directories retain sphere data, scripts
and full-precision trajectory dumps. NPZ files embed continued state/models.

Source controls span three screening strengths, composed DLVO interactions,
both cutoff choices, triclinic/partial cells and primitive image pressure.
Maximum trajectory force/energy differences are 1.39e-15/1.34e-15. At
identical coordinates forces/pressure differ by at most 2.23e-16/2.09e-17.
Torque-free native angular velocities stay exactly constant. Native
polydispersity and force shifts are checked independently of source.

Energy-drift refinement ratios span 3.99978 to 4.00003. Analytic formulas
and shifted limits through kappa=1e-300 differ by at most 1.57e-12 relative.
[Equations, radius conventions and limits](../../../docs/surface-screening.md)
