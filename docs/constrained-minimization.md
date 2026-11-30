# Energy minimization with fixed distances

`minimize(..., constraints=Rattle(...))` relaxes point-particle coordinates
on the fixed-distance surface. JSON runs can combine top-level `constraints`
with `minimize`; a protocol uses a zero-step minimization stage followed by
its dynamics stages.

```python
from matterweave import MinimizationSettings, Rattle, minimize

result = minimize(state, potentials, MinimizationSettings(ftol=1e-8),
                  constraints=Rattle(((0,1,1.),)))
```

Initial coordinates are projected to the requested distances. Each force
and conjugate search direction is projected onto the tangent space, and
each trial position is retracted using the existing distance solver.
Backtracking tests the actual conservative energy after projection.
`dmax` bounds each accepted Cartesian component move after retraction;
initial feasibility projection is separate from this step bound.

The optimization metric is Euclidean, independent of particle masses.
`force_norm` is the norm of the tangent force. `evaluation.forces` remains
the physical conservative force, which generally has a nonzero normal
component balanced by constraint reactions at equilibrium. The returned
State preserves velocities, cell, IDs and MD step and records the constraint
degrees of freedom. Following dynamics performs its normal initial velocity
projection. Singular/dependent constraint sets fail explicitly.

All existing conservative point potentials, including variational charge
models, can be used. [Finite bodies](finite-constraints.md) retain independent
orientation gradients while their centers satisfy the distance graph.
NPT, custom integration and hard reflections remain unsupported with constraints.
Checkpoint/protocol continuation after a completed constrained relaxation
is exact and embeds the input, without needing the original files.

This intentionally differs from LAMMPS `fix shake/rattle` during
minimization. Source replaces each constraint by `K*(r-d)^2`; native keeps
the requested distance within its geometric tolerance. A neutral dimer
under opposite forces of magnitude `F` has native minimum `E=-F*d`.
The source restraint minimum is `r=d+F/(2*K)`,
`E=-F*d-F^2/(4*K)`, approaching the constrained result as stiffness grows.

The [benchmark](../benchmarks/constraint_minimization.py) checks three
independent analytic dimer minima and 12 unchanged source restraint runs.
Successive source stiffness controls start from the preceding source
minimum to resolve the increasingly stiff direction. Native tests also
check a rigid triangle with a known optimal rotation, mass independence,
step bounds, singular sets, CLI execution and file-independent protocols.
[Measurements and reproduction](../benchmarks/results/constrained-minimization/README.md).

The consulted [SHAKE/RATTLE manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_shake.rst)
and [`FixShake::bond_force`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/RIGID/fix_shake.cpp)
are from revision `06428256f980b63d014d81b9ad973a6141976a1b`. Source harmonic
restraint minimization is a limit comparison, not an identical algorithm.

[Static force-subspace minimization](projected-minimization.md) also supports
constant coordinate masks, group translations and line/plane motion. It
uses one final projector and cannot combine with the distance solver.

The same tangent/retraction geometry supports
[steepest descent](steepest-descent.md) with method="sd".
