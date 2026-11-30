# Constant-flow momentum constraint

FlowMomentumConstraint applies the common group acceleration used by
source fix flow/gauss. In each enabled direction it cancels the net force
already accumulated on a selected group:

```text
F_total = sum(F_j)
M = sum(m_j)
a_added = -F_total/M
F_i_new = F_i + m_i*a_added
```

This preserves the group's existing momentum during ordinary fixed-mass
NVE integration. It uses the supplied initial velocities; it does not
set a target speed or remove center motion. For example:

```python
from matterweave import FlowMomentumConstraint, ElectricField

potentials = [ElectricField((.01, -.02, .03)),
              FlowMomentumConstraint((1, 0, 1))]
```

directions supplies three booleans or integer zero/one flags. Disabled
components remain unchanged. particles selects distinct persistent IDs;
None follows all owners. An empty group has no effect. max_atoms defaults
to one million and bounds the owner count examined by this modifier.

## Mass weighting and order

All selected particles receive the same added acceleration, so the force
correction is proportional to mass. This differs from the arithmetic
per-owner redistribution supplied by [AverageForce](average-force.md).
Unequal masses retain their relative accelerations while the net group
acceleration vanishes in enabled directions.

Place the constraint after the force models it should balance. Later
forces remain active. The [example input](../examples/flow_momentum.json)
keeps the electric field before the flow constraint. The ordering is
serialized and retained by both engines, protocols and checkpoints.
Optimized bonded/pair terms follow the same ordered native sequence.

The correction acts on translational center forces for points, spheres
and bodies. Intrinsic torques, charge data, contact history, particle
radii, preceding potential energy and preceding force virial remain
intact. The external correction adds no global virial, matching the
source. It leaves velocity and thermal-degree metadata unchanged.

Other momentum updates, including thermostat operations, can change the
group momentum. The constraint balances accumulated forces at its place
in the model sequence. NVE checks demonstrate the momentum invariant;
thermostatted comparisons demonstrate matched force/integration behavior.

## Response and work

apply(state, forces) accepts one force vector per owner and returns
FlowMomentumResponse with corrected forces, active ids, original_force,
applied_acceleration, applied_force, resulting_force and
mechanical_power_change. The force totals include all three components;
only enabled components receive a correction. Applied force and power
are measured from the actual rounded force change.

For exact group arithmetic the instantaneous correction power is

```text
power = a_added dot sum(m_i*v_i)
      = -F_total dot V_center  (enabled components)
```

The field supplies no conservative potential or accumulated heat/work
counter. Native preserves the preceding model energy and suppresses
conserved extended-energy output for the driven sequence. Source's
optional energy output accumulates its per-force-evaluation power counter;
it is separate from the instantaneous force branch implemented here.
The analytic benchmark checks total mechanical energy change against
integrated constant correction power. Native minimization rejects this
dynamics-only modifier, following the source's MD-only application.

## Arithmetic and continuation

Mass sums, force sums, the acceleration ratio and its dimensional force
products use rational intermediates before final rounding. Finite
corrected forces can survive overflowing bare group totals or an
unrepresentable intermediate acceleration. Public response diagnostics
require their requested aggregate values to fit finite range and raise
ValueError otherwise. The force evaluation remains available when only
those diagnostics overflow.

Style flow_momentum_constraint serializes directions, particles and
max_atoms. Checkpoints retain force/virial phase along with the ordered
models; no separate momentum target or mutable flow state is needed.
The [Python runner](../examples/flow_momentum.py) reports the constraint
response and before/after group momentum:

```sh
PYTHONPATH=. python3 examples/flow_momentum.py
PYTHONPATH=. python3 -m matterweave --input examples/flow_momentum.json \
  --backend numpy --pressure --checkpoint flow.npz
```

## Source references and validation

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [flow/gauss manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_flow_gauss.rst) and
[force, mass and work implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_flow_gauss.cpp).
The source caches its static group mass during setup. Native uses the
current supplied masses at each snapshot; benchmark runs keep group
membership and masses fixed.

The [archive](../benchmarks/results/flow-momentum/README.md) contains 340
matched source controls and 13940 frames, 24 independent force/trajectory/
work checks and 353 exact continuations. All seven active direction
choices, mixed masses, subsets, bonded forces, electric/body forcing,
late-force ordering, baths and finite-particle centers are exercised.
Two separate force-only snapshots retain actual source nonfinite forces
from overflowing totals/acceleration and finite zero native forces.
They are excluded from matched trajectory totals.
