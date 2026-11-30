# Energy minimization in static force subspaces

Native minimization accepts one final static force projector after
conservative energy terms:

```python
from matterweave import AverageForce, MinimizationSettings, minimize

terms = (springs, AverageForce((0., None, 0.), particles=(0, 2)))
result = minimize(state, terms, MinimizationSettings(ftol=1e-10))
```

On x and z, selected owners move together by the same translation; their
y coordinates relax independently. The underlying energy is minimized
within this fixed coordinate subspace. Particle masses do not weight
the optimization metric.

| Final model | Allowed translations from the initial positions |
| --- | --- |
| ForceOverride with only zero/None | Zero components keep selected coordinates fixed; None components are free. |
| AverageForce with only zero/None | Zero components translate selected owners together; None components are free. |
| ForceProjection, line mode | Each selected owner moves along its fixed world direction. |
| ForceProjection, plane mode | Each selected owner moves in the plane normal to its fixed world direction. |

Unselected owners retain unrestricted translations. The projector must be
last and the only force modifier. IDs and direction are fixed throughout
relaxation. Regions, expressions, nonzero offsets, multiple modifiers,
later force terms and simultaneous RATTLE distance constraints are rejected.
All preceding terms must meet the existing conservative minimization
requirements. For a conservative external load, include its energy model
before the static projector. Driven/velocity-dependent preceding terms
remain invalid. The MD behavior and flags of the force models are unchanged.

## Gradients, geometry and convergence

For a constant orthogonal projector P, the force in the allowed subspace
is P times the full conservative force. The nonlinear conjugate-gradient search, or
[steepest descent](steepest-descent.md), uses this force and projects its
search directions.
Trial displacements are also projected relative to the initial positions,
keeping the affine subspace anchored rather than accumulating constraint
drift. Frozen coordinate components remain unchanged exactly. General
linear relations are preserved to stored coordinate precision. Body
orientations retain their independent conservative torque gradients.

Energy can remain nonzero at constrained equilibrium: a frozen spring
can carry a reaction force even though its allowed-direction force is zero.
result.force_norm measures the allowed gradient, and evaluation.forces
contains projected forces. The retained energy is the complete underlying
potential energy. Velocities, cell, IDs, types, charges, spin, MD step and
other State metadata are preserved except for variational charge updates
already performed by the underlying energy models. No MD degrees of
freedom or continuing positional constraint is inferred from minimization.

Large unwrapped coordinates and nonzero reactions require care near a
minimum. Rounding a trial coordinate can change reaction energy while its
true allowed-direction energy change is below resolution. Native retains
the unprojected reaction and estimates this work uncertainty from reaction
magnitude and coordinate spacing. A resolved energy decrease follows the
ordinary line-search condition. Within that uncertainty, a trial is accepted
only when the predicted decrease is also below resolution and the restricted
force norm falls. The requested force tolerance is unchanged. Each energy
sample evaluates the conservative prefix once; extra projections do not
count as additional energy evaluations.

## Examples and run files

The registered force styles work in the ordered potentials list with the
existing minimize settings. The
[example input](../examples/projected_minimization.json) combines captured
particle springs and a zero-offset group translation. It requests zero MD
steps after relaxation:

```sh
PYTHONPATH=. python3 examples/projected_minimization.py
PYTHONPATH=. python3 -m matterweave --input examples/projected_minimization.json \
  --backend numpy --pressure --checkpoint relaxed.npz
```

Minimization uses the same native energy engine independently of the MD
backend. A subsequent zero-step snapshot/checkpoint or dynamics run retains
the minimized coordinates and normal force-model ordering. The
[distance-constrained minimizer](constrained-minimization.md) remains a
separate supported path; these static projectors cannot be combined with
its distance solver.

## Source references and validation

The conventions were checked at LAMMPS revision
06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):

- [min_style manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/min_style.rst),
  [conjugate-gradient implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/min_cg.cpp)
- [setforce](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_setforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_setforce.cpp)
- [aveforce](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_aveforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_aveforce.cpp)
- [lineforce](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_lineforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_lineforce.cpp)
- [planeforce](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_planeforce.rst) and
  [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_planeforce.cpp)

The [archive](../benchmarks/results/projected-minimization/README.md)
contains 351 matched final minima, complete source iteration output,
forty independent checks, uniform/unequal spring stiffnesses and analytic
restricted-quadratic solutions. Native and source use different line
searches, so intermediate iteration equality is not claimed. Native
preserves the MD step and velocities; the source uses minimization steps
and its own working vectors. Seventy-eight source runs stop with zero
line-search alpha before their requested force tolerance; records retain
the actual residual and a stiffness-based comparison bound. All native
controls satisfy the requested 1e-10 restricted-force tolerance. Source
restrictions are broader in some cases; native deliberately accepts only
the constant conservative subspaces described above. Accelerated variants,
RESPA, box minimization and damped minimizers were not executed.
