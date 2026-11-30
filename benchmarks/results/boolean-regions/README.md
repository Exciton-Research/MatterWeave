# Boolean region source controls

Reproduce from the package root with NumPy and serial LAMMPS, revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/boolean_regions.py --lmp /path/to/lmp --out /tmp/mw-boolean
```

`results.json` records 90 controls, 810 matched frames, 90 exact
continuations, independent actuator-work refinement and two separate
original-source discrepancy audits. Source directories retain scripts,
data and complete dumps. NPZ files embed the continued state, composite
geometry and motion formulas.

Controls cover unions, intersections, differences, nesting, exterior
volumes, open children and moving children with harmonic, Morse and
LJ 9-3 walls, in NVE/NVT/selected xy NPT. Maximum position/force/energy
differences are `9.78e-15` / `3.96e-11` / `9.82e-13`; cell lengths agree
exactly here. MTK is disabled in matched selected-axis pressure controls.

The original source exterior union loses the nearby wall in a disjoint
sphere control. Native gives the independent E=0.64 and F=(1.6,0,0).
Matched exterior-union trajectories use the explicit source De Morgan
intersection of complemented children. Original union input/output is
retained under `original-source-exterior-union`.

Source Boolean parents can also apply a second transform to child
contacts when the child rotation flag is set. The unchanged zero-angle
rotation plus translation audit retains a `1.61e-4` force discrepancy
with exactly equal reported energy. Native matches the independent plane
force within `9.72e-17`. Matched pure translations omit the unused
`rotate` keyword. The original flagged trajectory is retained under
`original-source-child-rotation`.

Independent moving-wall work refinement, including separately translating
and rotating children, gives ratios `4.000003` and `4.000001` on halving
dt. Branch clipping follows exposed child surfaces and does not construct
distances to new composite seams.

[Volume, contact and driving-work conventions](../../../docs/boolean-regions.md)
