# Shifted FENE source controls

Reproduce from the package root with NumPy and serial LAMMPS including
MOLECULE, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/expanded_fene.py --lmp /path/to/lmp --out /tmp/mw-expanded-fene
```

`results.json` retains 16 source controls (176 frames), four second-order
energy refinements and 24 exact NVE/NVT/NPT continuations. Source directories
contain original data, scripts and complete trajectory dumps. Top-level NPZ
files embed continued native state and model parameters.

Positive, negative and zero shifts, including the formal negative shifted
distance branch, are compared with typed coefficients, two springs and a
nonbonded LJ model with explicit 0/1/1 molecular weights. Maximum trajectory
force/energy differences are 9.38e-13/3.91e-14; same-state forces differ by
at most 2.56e-13. Independent analytic energy/force errors remain below
1.34e-15/2.23e-15. Timestep-halving energy ratios span 3.9976 to 4.0023.

Source controls avoid its logarithm clamp. Native valid-domain derivatives,
singularities and zero-repulsion limits are checked separately.
[Equations and supported scope](../../../docs/expanded-fene.md)
