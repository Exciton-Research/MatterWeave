# Quadratic interpolation during minimization

MinimizationSettings(line_search='quadratic') adds a bounded directional-
force secant step when a trial is rejected and its energy is locally
consistent with a quadratic well. Both cg and sd support this option:

```python
from matterweave import MinimizationSettings, minimize

settings = MinimizationSettings(line_search='quadratic', ftol=1e-9)
result = minimize(state, potentials, settings)
```

The default remains line_search='backtrack'. An explicit backtrack choice
reproduces the existing default. Supported strings are exactly backtrack
and quadratic; other choices raise ValueError.

## Interpolation and safeguards

The search samples the force along its current direction at two trial
distances. Positive curvature supplies a secant estimate of the distance
at which the directional force vanishes. Interpolation requires agreement
between the observed energy change and the trapezoidal directional work
within ten percent, allowing floating energy and static-reaction rounding.
The estimated distance must be positive, finite and smaller than the
initial bounded trial distance. At most one such estimate is tried per
outer iteration. Other rejected trials halve the distance.

Trial acceptance retains the existing sufficient-decrease test, energy
rounding safeguards, displacement/rotation bounds, invalid-trial recovery
and evaluation budget. Restricted searches retain anchored static
subspaces or distance retraction. A successful trial is accepted without
additional interpolation. Consequently this option can improve a rejected
step without requiring a fully minimized line at each outer iteration.

Directional products, differences and secant ratios use exact rational
arithmetic over their floating inputs until the final distance is rounded.
A finite secant root can therefore survive intermediate directional-force
differences that exceed floating range. There is no fixed absolute
force-squared threshold for interpolation. A large constant energy offset
can still be handled through the directional forces.

For U=5*x*x/2 starting at x=1 with dmax=10, the initial overshoot gives a
secant trial at x=0: one outer iteration and three energy/force evaluations.
For U=(x*x+3*y*y)/2 starting at (1,1), the first steepest-descent line has
minimum (9/14,-1/14), with energy 3/14. These are independent closed checks.

## Inputs and continuation

Put line_search inside the JSON minimize object:

```json
{"minimize": {"method": "sd", "line_search": "quadratic", "ftol": 1e-9}, "steps": 0}
```

See the [input](../examples/quadratic_linesearch.json) and
[Python example](../examples/quadratic_linesearch.py):

```sh
PYTHONPATH=. python3 examples/quadratic_linesearch.py
PYTHONPATH=. python3 -m matterweave --input examples/quadratic_linesearch.json \
  --backend numpy --pressure --checkpoint quadratic.npz
```

Protocols embed the selected option, including a zero-step minimization
stage followed by NVE/NVT. Deleting the source JSON before execution and
restoring a later checkpoint retains exact remaining trajectory behavior.
[Force-norm selection](minimization-norms.md), [steepest descent](steepest-descent.md)
and [static subspaces](projected-minimization.md) remain available together.

## Source references and differences

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [min_modify manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_modify.rst), line quadratic
- [line-search implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_linesearch.cpp), linemin_quadratic
- [cg](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_cg.cpp) and [sd](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_sd.cpp) outer iteration

Both implementations use directional-force secants and local energy
consistency. LAMMPS can interpolate trials that already satisfy decrease,
permits repeated estimates, uses an absolute EPS_QUAD force threshold and
forms intermediate floating squares. Native makes one bounded attempt
following rejection and retains its established rounding-aware acceptance.
It has no absolute force floor. Iteration paths and evaluation counts can
differ; matching final minima does not establish identical line searches.
Body rotation and distance retraction retain native gradient conventions.

The [validation archive](../benchmarks/results/quadratic-linesearch/README.md)
contains matched final minima, full source iteration records, independent
restricted-well checks, arithmetic/absolute-floor audits and an exact
protocol continuation. Unit checks also cover nonlinear LJ, body orientation,
distance constraints, invalid trials and budget limits. Accelerated source
variants, RESPA and box minimization were not executed.
