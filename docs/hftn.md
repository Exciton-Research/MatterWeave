# Hessian-free truncated Newton relaxation

Set method='hftn' to relax conservative energy through a trust-region
Newton method:

```python
from matterweave import MinimizationSettings, minimize

result = minimize(state, potentials,
    MinimizationSettings(method='hftn', ftol=1e-9, maxiter=1000))
```

Each outer step builds a local quadratic energy model. An inner conjugate
gradient solve obtains a Newton displacement without forming a dense
Hessian. Force differences at nearby configurations supply Hessian-vector
products. Nonpositive curvature or a step leaving the trust region
truncates the inner solve at its boundary. The actual energy reduction
is compared with the quadratic prediction to accept the move and adapt
the trust radius. This is energy minimization rather than artificial MD;
particle masses do not precondition the Newton system.

## Geometry, probes and retained state

The ordinary fixed-cell conservative-model checks apply. Point/sphere
centers and native body orientation can relax together, using the existing
generalized coordinate rotation_scale*angle. Force probes on a body use
world-frame exponential rotations and parallel transport their torque rows
back to the current configuration. RATTLE center probes retract onto the
distance manifold and project back into its current tangent. The existing
fixed zero/None masks, zero-offset force averages and line/plane subspaces
retain their anchored geometry. Static projectors and RATTLE remain
separate supported paths.

An accepted move respects dmax per Cartesian component and amax for body
rotation. Geometry probes are internal force evaluations, not accepted MD
or minimization frames. Symmetric probes normally use the source central
difference scale (3000*machine_epsilon)^(1/3), bounded initially by the
configured geometry scales and enlarged when coordinates require it.
When one side is outside the model's domain, a valid one-sided difference
is used. Both invalid sides shorten the probe within the evaluation budget.

The returned State retains physical velocities, spin/angular momenta,
cell, IDs and MD step. Variational charges follow the returned accepted
configuration and its evaluation, rather than a temporary Hessian probe.
Checkpoints preserve completed relaxation and subsequent dynamics;
partially completed Newton solves are not checkpointed.

## Numerical and source conventions

The native method follows the source trust-region/truncated-CG design,
with these explicit differences:

- The initial trust radius comes from the allowed displacement/rotation
  scales. Source scales it with the force norm, which can prevent motion
  after a change of energy units.
- Native central probes reuse the accepted state. Source switches between
  forward and central differences at a fixed force threshold and often
  reevaluates the accepted configuration.
- Native inner solves allow at least one direction, even for a small
  system close to equilibrium. Source can set the inner count to zero
  near roundoff for fewer than twenty unknowns. Native caps the inner
  solve at 100 directions; source can use more for large systems.
- Exact finite-input contractions and scaled norms retain small forces
  and curvature. Native detects nonpositive curvature by its sign rather
  than a fixed machine-epsilon curvature threshold.
- Native allows a tied energy when its predicted decrease is unresolved
  and the force norm improves, preserving the existing minimizer's
  treatment of large constant energy offsets.
- All three native force norms and inclusive tolerance rules apply.
  Source HFTN rejects norm=max. The native energy criterion uses the
  existing relative energy scale; source includes a fixed energy floor.
- Native counts the initial evaluation, all probes and attempted trials
  against maxeval. A partial inner solve or rejected move cannot replace
  the accepted state when this budget expires. Exactly zero motion above
  the force tolerance is an unsuccessful stalled trust region.

The source may label zero displacement as energy tolerance even with
etol=0. Native does not treat that event as convergence. Iterations count
accepted moves, while probes and rejected trial attempts consume the
evaluation budget. The returned evaluation always describes the returned
state. line_search and the damped minimizer dt/fire controls do not alter
this method.

## Inputs and validation

```json
{"minimize": {"method": "hftn", "ftol": 1e-9,
              "maxiter": 1000, "maxeval": 10000}, "steps": 0}
```

See the [input](../examples/hftn.json) and [runner](../examples/hftn.py).
A protocol minimization stage embeds the method and convergence settings,
and completed-relaxation continuation works after deleting the source input.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [style manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_style.rst),
[controls manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_modify.rst),
[HFTN implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_hftn.cpp),
[base minimization](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min.cpp). There is no separate HFTN
accelerator loop; KOKKOS uses the base implementation with restrictions
on extra degrees of freedom.

The [archive](../benchmarks/results/hftn/README.md) records matched relaxed
endpoints in 200 controls and their requested force tolerances. Native and source are
checked independently against the closed projected quadratic minimum;
iteration paths and evaluation counts are not claimed to be identical.
Fifty independent checks include dense positive-definite minima spanning
400 orders of energy
scale and constant energy offsets. Additional checks cover nonlinear
minima, native geometry, variational charges and 48 exact completed-state
continuations. Source resolution and budget cases remain separate audits.
