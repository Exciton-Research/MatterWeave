# Scheduled collective momentum removal

MomentumControl applies the existing [snapshot correction](momentum.md)
at scheduled completed steps, following source fix momentum:

```python
from matterweave import MomentumControl

control = MomentumControl(every=3, linear=(1, 1, 1), angular=True,
                          rescale=True)
```

linear selects mass-center velocity components to remove. angular removes
orbital rotation using unwrapped displacement from the selected mass
center. Intrinsic sphere/body spin is preserved. rescale restores the
selected translational kinetic energy when a nonzero corrected field
remains; a completely removed field stays zero. Energy restoration scales
all three components, including directions excluded from linear removal.
The relative orbital inertia threshold defaults to eigen_tolerance=1e-12.
Numerical limits and singular-mode conventions follow the snapshot kernel.

particles selects persistent IDs. Optional region intersects that group
with a current native volume at each action; moving, breathing and Boolean
definitions are embedded. Membership follows [native region rules](one-way.md),
including their documented open-region difference from source. Empty
selections have no effect. max_atoms defaults to one million and bounds
the examined owner count. Static disjoint groups or complementary volumes
can implement independent corrections of a specified partition. This
does not define a general dynamic chunk-label expression.

## Timing, energy and continuation

The initial frame remains unchanged. After each advanced step, correction
acts when absolute_step%every==0, after the final kick and bath operations.
Multiple end-of-step velocity operations act in written order. Region
poses are queried only on an actual scheduled action. apply(state) also
allows explicit snapshot application, including at scheduled step zero.

Positions, forces, particle spin, charge phase, contact history and removed
degrees of freedom remain unchanged. Reported kinetic energy and pressure
use corrected velocities. The operation adds no continuous force, energy
or virial. Without rescaling it removes collective kinetic energy; it
does not accumulate a heat ledger. Extended energy is unavailable for
this driven trajectory. Native rejects minimization and RATTLE combinations.

Point, sphere and body paths support NVE, NVT, Langevin and all pressure
modes. A velocity-dependent force retains its pre-impulse integration
cache, as for [one-way gates](one-way.md). Restart embeds the selection,
region, absolute clock and cached force phase, with no additional mutable
schedule counter. A correction immediately before saving is not repeated
on the initial resumed frame.

The pinned source thermostat uses a cached temperature for the first
chain half-step after an end-of-step momentum correction. When correction
changes kinetic energy, that temperature predates the impulse. Native uses
the current corrected kinetic energy. Directly matched NVT/selected-axis
NPT controls therefore use energy-preserving rescaling. Six additional
nonrescaled NVT trajectories are recorded as timestep consistency checks:
their differences decrease on halving dt. They are excluded from matched
totals. General triclinic integration also retains the existing
[symmetric shear convention](triclinic-pressure.md).

## Inputs and validation

Style momentum_control accepts every, linear, angular, rescale, particles,
region, eigen_tolerance and max_atoms. See the [input](../examples/momentum_control.json)
and [runner](../examples/momentum_control.py):

```sh
PYTHONPATH=. python3 examples/momentum_control.py
PYTHONPATH=. python3 -m matterweave --input examples/momentum_control.json \
  --backend numpy --pressure --checkpoint momentum.npz
```

References at revision 06428256f980b63d014d81b9ad973a6141976a1b
(13 Nov 2026): [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_momentum.rst),
[group implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_momentum.cpp),
[chunk implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_momentum_chunk.cpp),
[orbital solve](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp) and
[thermostat chain](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp).
Source orbital thresholds, energy-ratio arithmetic and chunk rescaling
differences remain documented in the [snapshot](momentum.md) and
[chunk](chunk-momentum.md) references.

The [archive](../benchmarks/results/momentum-control/README.md) records
474 directly matched source controls and 19434 frames, 56 independent
analytic checks, six separately classified thermostat refinements and
510 exact continuations. Controls include static and moving groups,
independent static/spatial partitions, gate ordering, all particle shapes,
all baths/pressure modes, active MDR memory, dynamic charge phase and a
deleted-input staged protocol.

At protocol boundaries, an embedded step_offset translates the engine
stage clock to the absolute schedule and region/target clock. Direct runs
use zero by default. Regression controls cross a stage boundary that is
not divisible by the event interval, and resume on both sides.
