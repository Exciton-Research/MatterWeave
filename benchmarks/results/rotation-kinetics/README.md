# Collective rotation temperature validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.rotation_kinetics \
  --lmp /path/to/lmp --out benchmarks/results/rotation-kinetics
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and DOF](../../../docs/rotation-kinetics.md).

[results.json](results.json) retains 172 matched controls and 344 static
source frames, three separate source audits and twelve independent checks.
Maximum scalar/tensor difference divided by max(1,abs(native)) is 3.270e-16.
Raw data, decks, screens and native/source results remain available.

Controls cover four particle shapes, groups, orthogonal/tilted/unwrapped
cells, boosts, explicit DOF, two dimensions, closed radial thermal fields
and actual SHAKE constraints. Constraint equilibrium distances equal the
input bond lengths, preserving geometry and inertia during source setup.
Source's usual dimension-sized extra DOF subtraction is retained; it does
not automatically remove three more rotational DOF.

Independent six-particle rigid-plus-radial fields have energy 3*a*a for
unit masses and radial speed a. Length scales .1, 1 and 10 and common
boosts preserve this result, with largest energy error 6.939e-18.

Nearly collinear audits preserve source's dimensional determinant test at
three length scales. Source drops the thin-axis mode at scales .1 and 1
and retains it at 10. Its temperatures/vectors match those branch
predictions with largest error below 3.4e-21. Native relative inertia rank
removes the prescribed rigid motion consistently, leaving energy below
3.3e-31 across the audited scales.
