# Scheduled one-way region gates

OneWayGate reverses a particle's center-velocity component when it has
the wrong sign inside a selected region. It follows source fix oneway:

```python
from matterweave import OneWayGate, BlockRegion

gate = OneWayGate(BlockRegion((0., 2.5, 0., 8., 0., 8.)),
                  direction='x', every=3)
```

direction is x, -x, y, -y, z or -z, case-insensitive. every is a positive
integer interval in absolute simulation steps. particles selects distinct
persistent IDs; None follows all owners. max_atoms defaults to one million
and bounds the owner count examined. An empty selected group has no effect.

## Integration order

The gate acts after the completed velocity kick, charge phase and nuclear
bath operations, before reporting the new frame. It leaves positions,
forces and integration caches intact. For a free particle starting at
x=.5 with vx=-.3 under acceleration .4 and dt=.1, the first completed
step reaches x=.472 and pre-gate vx=-.26. The gate reports vx=+.26.
Reversing the half-step velocity would give a different result.

The initial frame remains as supplied. Each advanced step is gated only
when step%every==0, including after a restart or protocol transition.
apply(state) also provides a snapshot operation: it acts on the supplied
state whenever that state's step is scheduled, including step zero when
called explicitly. Unchanged snapshots are returned directly.

Each selected velocity component is negated only when its sign is wrong.
Zero, including signed zero, is unchanged. Particle speeds and kinetic
energy are preserved at the impulse. Orbital momentum may change;
intrinsic sphere/body rotation, charges, charge velocities and contact
history remain intact. No continuous force or potential energy is added.

Multiple gates and [momentum corrections](momentum-control.md) act in their written order. Opposite gates on the same
component therefore give the direction of the last applicable gate.
Native rejects RATTLE combinations because a component reversal can
violate pair velocity constraints. Minimization is also rejected.

## Region and force phase

Selection uses current primary-cell coordinates and the existing
[region volume rules](boolean-regions.md), with closed side-in boundaries
included. Primitive, open, moving, breathing and nested Boolean volumes
are supported. Region poses are evaluated only at an actual scheduled
gate operation. An unused moving expression at an intermediate step or
in the initial force evaluation is not invoked.

OpenRegion keeps the underlying primitive volume for this native selection.
The pinned source's open-region match accepts all positions; its oneway
fix consequently acts globally for that region. This difference is
recorded in a separate source audit.

Point, sphere and body paths apply the operation after standard NVE, NVT,
Langevin and pressure integration. The completed velocity supplies the
reported kinetic tensor, including changed off-diagonal pressure. A
velocity-dependent force retains its pre-impulse integration cache;
response functions evaluated afresh at the new velocity may differ.
Checkpoints preserve that cached phase and the full region definition,
so restarting immediately after a scheduled reversal remains exact.

## Inputs and continuation

Style one_way_gate nests a region specification and accepts direction,
every, particles and max_atoms. Shape expressions and parameters are
embedded recursively. There is no external region file or mutable gate
counter to restore. The absolute step supplies the schedule and pose.

The [input](../examples/one_way.json) and
[Python runner](../examples/one_way.py) show a gate with weak acceleration:

```sh
PYTHONPATH=. python3 examples/one_way.py
PYTHONPATH=. python3 -m matterweave --input examples/one_way.json \
  --backend numpy --pressure --checkpoint gate.npz
```

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [oneway manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_oneway.rst),
[end-of-step implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_oneway.cpp),
[region membership/remapping](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp) and
[source thermostat/pressure order](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp).

The [archive](../benchmarks/results/one-way/README.md) contains 428 directly
matched source controls and 13268 frames, 24 independent accelerated
piecewise paths, one open-volume convention audit and 479 exact
continuations. The latter include active MDR memory, dynamic charges,
all particle shapes, all pressure modes, a plain gate with Langevin and
a deleted-input two-stage protocol.

Twenty-one additional triclinic controls are recorded separately as
integration consistency checks. The existing [symmetric shear splitting](triclinic-pressure.md)
differs from the pinned source at finite timestep, including when the
gate is disabled. Source does recompute its kinetic tensor. Seven
fixed-duration refinements show decreasing differences on halving dt;
these trajectories are excluded from directly matched totals.

At protocol boundaries, an embedded step_offset translates the engine
stage clock to the absolute schedule and region/target clock. Direct runs
use zero by default. Regression controls cross a stage boundary that is
not divisible by the event interval, and resume on both sides.
