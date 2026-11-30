# Scheduled scalar and particle heat exchange

HeatDrive applies the existing momentum-preserving heat kernels at scheduled
completed steps, following source fix heat:

```python
from matterweave import HeatDrive

hot = HeatDrive(.1, every=3)
field = HeatDrive('.02+.005*x+.001*mass', particle=True, every=3)
```

Positive rates heat and negative rates cool. Each action uses
energy=rate*every*dt, with the current integration timestep. It changes
thermal translational velocities while retaining selected aggregate
momentum. It adds no continuous force or potential energy. Intrinsic
sphere/body spin, charges, charge velocities, contact memory and geometry
remain unchanged.

## Scalar and particle rates

The default scalar mode adds the requested energy to the selected group's
non-center kinetic energy K, using factor=sqrt((K+energy)/K). The selected
mass-center velocity is retained. Complete cooling is allowed; excessive
cooling raises ValueError. Nonzero heat requires a nonempty selection with
nonzero thermal motion. A zero rate is inactive even for a stationary or
empty group. Finite-range and large-drift arithmetic follow
[scalar heat exchange](heat-exchange.md).

rate can be a finite scalar or an expression in absolute step s and named
parameters. With particle=True, it instead provides each selected owner's
rate. Expressions can then also use x/y/z (primary coordinates), xu/yu/zu,
vx/vy/vz, id, type, mass and q. IDs follow native persistent numbering,
including zero-based array IDs. Material fields use the current State,
including evolved charges and finite-particle masses. Only selected owners'
expressions are evaluated. max_operations bounds expression work per action.

Particle mode uses the source atom-style rule: every owner's scale uses
the common group K, then a common mass-mean velocity increment is removed
to preserve momentum. Its measured heat generally differs from the sum
of the per-owner event energies. A constant particle field gives the
same physical update as the same scalar rate, without multiplying that
energy by the number of owners. Varying particle scales follow the source
rule's documented boost dependence. See [particle heat fields](particle-heat.md)
for equations, actual-energy diagnostics and numerical limits.

## Selection, timing and continuation

particles selects persistent IDs. Optional region intersects that group
with a current volume, following [native membership rules](region-kinetics.md).
Moving, breathing and Boolean definitions are embedded. Native OpenRegion
retains its underlying volume; source's open-region selection difference
remains documented in the snapshot heat reference. max_atoms defaults to
one million and bounds the examined owner count. dimension=2 changes x/y
thermal velocities while retaining z; default dimension=3 changes all axes.
It does not change the simulation's pressure normalization or constrain
out-of-plane motion.

The initial frame is retained. Each advanced step acts when
absolute_step%every==0, after the completed kick and bath operations,
before kinetic energy and pressure are reported. Written order determines
interaction with other scheduled velocity operations. Unused force
phases do not evaluate rates or region poses. Native rejects minimization
and RATTLE combinations. Point, sphere and body paths support all existing
ensembles; combining heat exchange with another bath applies both operations.

The interval and expressions retain absolute steps through staged
protocols. An embedded step_offset translates the engine's stage-local
clock; the protocol supplies it automatically, as for scheduled charge
updates. Direct runs use zero by default. Region poses use the same
translated clock. Nuclear bath ramps retain their established stage-local
clock. Restart preserves these clocks without repeating the saved action.

Each heat event uses the timestep active at that event, even when an
interval crosses a stage boundary. For every=3, rate=.1, five steps at
.001 followed by seven at .002 produce events at steps 3,6,9,12 and total
requested heat .0021. This follows source rate*every*current_dt; it does
not integrate the earlier timesteps inside that interval.

response(state,dt) returns HeatDriveResponse with state, scheduled and
exchange. exchange is None off schedule; otherwise it is the complete
HeatExchange or ParticleHeatExchange record. apply(state,dt=...) returns
only State. There is no cumulative heat ledger. The source fix's reported
scalar is its last scale (arithmetic mean scale for particle mode), not
accumulated energy. Extended energy is unavailable for the driven path.

Checkpoints embed the rate, parameters, selection, region and clock,
and retain cached pre-impulse velocity-dependent forces, active charge
phase, body rotation, contact history and bath/piston state. Protocol
continuation also embeds each stage's timestep and works after deleting
the original input.

## Inputs and validation

Style heat_drive accepts rate, every, particle, particles, region,
dimension, parameters, max_atoms and max_operations. See the
[input](../examples/heat_drive.json) and [runner](../examples/heat_drive.py):

```sh
PYTHONPATH=. python3 examples/heat_drive.py
PYTHONPATH=. python3 -m matterweave --input examples/heat_drive.json \
  --backend numpy --pressure --checkpoint heat.npz
```

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_heat.rst),
[scalar/particle implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_heat.cpp) and
[region group contractions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp).
Native inherits the snapshot kernels' intentional finite-range, zero-heat
and complete-cooling conventions. eHEX coordinate corrections are outside
this HEX implementation.

The [archive](../benchmarks/results/heat-drive/README.md) records 589 matched
source controls and 25298 frames, 18 independent analytic paths and 619
exact continuations. Source controls include particle material/velocity
expressions, signed rates, group/region selections, boosts, two timesteps,
two-dimensional thermal fields, operation ordering and a timestep change
across an incomplete interval. Native continuations include all particle
shapes/ensembles, active MDR memory, dynamic charges and a deleted-input
protocol. Absolute-clock regressions also check the earlier gate,
momentum and temperature operations at nonaligned stage boundaries.
