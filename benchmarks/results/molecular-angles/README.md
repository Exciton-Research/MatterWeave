# Molecular angle source controls

Reproduce from the package root with NumPy and serial LAMMPS including
MOLECULE and EXTRA-MOLECULE at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/molecular_angles.py --lmp /path/to/lmp --out /tmp/mw-molecular-angles
```

`results.json` contains 12 matched source controls (252 frames), independent
angular energy checks, eight exact endpoint limits, three second-order
energy refinements and 18 exact embedded continuations. Source directories
retain all original data, scripts and full-precision trajectory dumps;
top-level NPZ files contain restart states.

Maximum raw trajectory force/energy differences are 1.00e-15/2.50e-16.
Same-state force/pressure differences are below 2.23e-16/3.26e-19.
Independent angular energy errors are below 1.67e-16. Halving dt produces
energy-drift ratios between 4.0000005 and 4.000034. Native NVT and orthogonal
NPT continuation checks supplement fixed-cell source NVE comparisons.

The reference trajectories avoid the source cosine-delta sine clamp. Native
near-collinear behavior is checked analytically and documented separately.
[Equations, import conventions and limits](../../../docs/molecular-angles.md)
