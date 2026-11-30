# Intrinsic torque on finite-size particles

`IntrinsicTorque` adds a prescribed space-frame torque to each
selected finite-size particle. It changes spin through the existing
integrator, with no center force, scalar potential energy or virial.

```python
from matterweave import IntrinsicTorque, evaluate

model = IntrinsicTorque((.01, -.02, .03), particles=(1, 2, 3), every=3)
result = evaluate(state, (model,))
print(result.torques, model.total_torque(state))
```

This is an intrinsic per-owner torque, rather than a collective torque
created by forces on a group of point particles. Current masses/radii/
semiaxes determine angular acceleration through the spin integrator; the
applied torque itself is independent of mass and shape. Sphere angular
velocities and body space-frame angular momenta evolve normally.

## Selection and force schedule

particles=None selects all current owners. Explicit IDs are distinct
integers and must exist at evaluation. Nonzero active torques require
selected spheres or bodies with nonzero semiaxes. In a mixed body/point
State, select only the finite-size owners. Native rejects a nonzero
intrinsic torque on a point slot. Empty selection and zero torque are
inactive, including for a point-only State.

every is a positive integer, default one. The torque is added when
State.step%every==0, including the initial step zero. It is absent on
intervening force evaluations. This is a force schedule, not an end-step
angular-momentum impulse: velocity-Verlet endpoint half kicks retain the
usual weights. The schedule uses the global restored step on restart.

An optional Region intersects the candidate group. Membership uses
primary coordinates on periodic lattice axes, current cell geometry and
State.step. Moving regions therefore update with the force schedule.
The established region convention uses physical volume membership for
open regions. max_atoms defaults to 1000000 and bounds candidate IDs and
constructor iterators before region selection. Invalid components, IDs,
regions, intervals or limits raise ValueError.

A current Cell is needed only when region geometry requires it. Free
finite-body spin without a cell is supported. Numeric torque has three finite signed components.
[Spatial and step-dependent expressions](torque-fields.md) can supply any
component, with explicit parameters and work bounds.

## Composition, work and continuation

The model composes additively with other native torques and force models.
Evaluation.forces is zero for this term, energy is zero and the virial is
zero. total_torque(state) sums the torques actually applied by this term
at the current scheduled selection; it is zero when inactive. A total
that cannot be represented raises ValueError even when individual torque
entries are finite.

The drive supplies rotational mechanical work, so reported potential or
thermostat extended energy is not asserted to be conserved. The native
model rejects energy minimization rather than assigning a fictitious
orientation energy. It installs no thermostat or rigid-body constraints.
Prescribed external torques on constrained aggregates require a separate
physical treatment.

The style intrinsic_torque supports both JSON potential forms, protocols
and embedded binary checkpoints. Region specifications, selected IDs,
interval and torque components are serialized. Source JSON can be removed
after loading; restored runs retain the torque model and schedule.

The [example run](../examples/intrinsic_torque.json) drives spherical spin:

```sh
PYTHONPATH=. python3 examples/intrinsic_torque.py
PYTHONPATH=. python3 -m matterweave --input examples/intrinsic_torque.json \
  --backend numpy --pressure --checkpoint spin-drive.npz
```

The [Python example](../examples/intrinsic_torque.py) reports final spin
and rotational energy. A unit-mass-independent torque does not imply
mass-independent angular acceleration.

## Source references and differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [addtorque/atom manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_addtorque_atom.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/fix_addtorque_atom.cpp)
- [collective torque distinction](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_addtorque_group.rst)

Native follows constant per-owner torque, current group/region selection
and the source force-evaluation schedule. Source global vector reports
the total existing torque before the fix changes it; it does not report
the added torque. It retains the last such total on inactive steps.
Native total_torque reports this model's currently applied contribution.
Benchmarks separately verify the source original-torque report while
comparing the resulting per-particle torque and spin.

Source allows torque storage on an intrinsic point slot; native rejects
that active configuration. Source open-block membership can match all
owners through its open-surface path; native uses the region's volume.
Both differences are retained in separate audits. Source also applies
its torque during minimization; native rejects this nonconservative model
there. [Expression fields](torque-fields.md) cover bounded scalar/per-owner
formulas. RESPA levels are outside this API. Accelerated variants were not executed.

The [archive](../benchmarks/results/intrinsic-torque/README.md) retains
matched sphere/body/mixed-source torque, spin, position and original-torque
outputs across geometry, selection, composition, region and schedule
controls. Independent checks use 100-digit sphere spin, closed body
orientation and scheduled/moving-region pulses. Twelve exact native
ensemble continuations include spin/orientation and restored schedules.
Source body orientation integrator identity is not asserted by comparisons
of its angular momentum; native orientation has a separate analytic check.
