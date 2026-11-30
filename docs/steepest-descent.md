# Steepest-descent energy minimization

Set method='sd' in MinimizationSettings to follow the current downhill
force at each minimization iteration:

```python
from matterweave import MinimizationSettings, minimize

result = minimize(state, potentials,
                  MinimizationSettings(method='sd', ftol=1e-9))
```

The default method='cg' retains nonlinear conjugate-gradient search.
Both methods use the existing native conservative energy engine, displacement
bounds, backtracking line search, force/energy tolerances and evaluation
budgets. sd resets its direction to the current downhill gradient on every
iteration. It carries no conjugate search history. For body orientations,
rotation_scale and amax retain their established meanings.

## Geometry, inputs and continuation

Unconstrained point/sphere/body/mixed relaxation, conservative orientation
gradients and the existing RATTLE tangent/retraction minimizer can use sd.
The [static force-subspace path](projected-minimization.md) also supports
sd with one final fixed zero/None force mask, zero-offset group average,
or line/plane projector. That path retains its anchored trial coordinates
and reaction-work rounding allowance. Unsupported driven models, variable
projectors, multiple/nonfinal modifiers and simultaneous static force
projectors plus RATTLE remain rejected.

The Euclidean optimization metric is independent of masses. Velocities,
MD step, cell and nonposition metadata keep their existing minimization
semantics. The same force tolerance and budget accounting apply to cg and
sd, including the initial energy evaluation. Invalid methods raise
ValueError. The related [QuickMin method](quickmin.md) provides damped
artificial dynamics with an explicit timestep and mass preconditioning.

In JSON, include method inside minimize:

```json
{"minimize": {"method": "sd", "ftol": 1e-9}, "steps": 0}
```

The [example input](../examples/steepest_descent.json) relaxes unequal-
stiffness springs while translating a selected group together. Its
[Python example](../examples/steepest_descent.py) reports method, convergence
and final coordinates:

```sh
PYTHONPATH=. python3 examples/steepest_descent.py
PYTHONPATH=. python3 -m matterweave --input examples/steepest_descent.json \
  --backend numpy --pressure --checkpoint descent.npz
```

A staged protocol can place method='sd' in a zero-step minimization stage,
then continue dynamics. Its normalized input and method are embedded in
protocol checkpoints. Reloading after source JSON deletion reproduces the
remaining dynamics exactly. A completed standalone minimization can also
be followed by the usual snapshot/checkpoint or dynamics workflow. Missing
method fields in existing inputs retain cg.

## Independent steps and source validation

For U=(x^2+3*y^2)/2 starting at (1,1), the native backtracking sd path first
accepts (.75,.25), then (.375,-.125), with energies .375 and .09375.
These two closed steps check that each direction is the current gradient.
Native backtracking and the source's selectable line searches need not
choose the same intermediate steps.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026):

- [min_style manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_style.rst)
- [steepest-descent implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_sd.cpp)
- [conjugate-gradient implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_cg.cpp)

The [archive](../benchmarks/results/steepest-descent/README.md) retains
351 matched final minima and their complete source iteration records,
forty-one independent checks, and exact deleted-source protocol
continuation. Uniform/unequal spring stiffnesses, all static subspaces,
geometry/group combinations, nonlinear LJ and closed step formulas are
covered. All native controls meet the requested 1e-10 force tolerance.
Source runs that stop early on zero line-search alpha retain their actual
residual and a stiffness-based endpoint comparison bound. Source iteration
identity, accelerated variants, RESPA, box relaxation and damped minimizers
are not claimed.

Both methods also support [selected force norms](minimization-norms.md)
with norm="two", "max" or "inf", independently of their search metric.
