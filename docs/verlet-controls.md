# Force-free and displacement-limited integration

ForceFreeIntegrator implements source nve/noforce: selected point particles
drift with their stored velocities, while their physical forces remain
available for output. DisplacementLimitedIntegrator implements source
nve/limit: selected particles receive both Verlet force half kicks, with a
speed limit after each kick to bound that step's drift distance.

```python
from matterweave import ForceFreeIntegrator, DisplacementLimitedIntegrator

wall_drift = ForceFreeIntegrator(particles=(0, 1))
bounded_motion = DisplacementLimitedIntegrator(
    max_displacement=.01, particles=(0, 1))
```

Pass one object as integrator to array_md.periodic_md. Run-file styles
force_free and displacement_limited select NumPy automatically. These perform
complete selected integration; do not supply an additional NVE integrator
or heat bath. particles selects zero-based owner rows. The integrator leaves
unselected rows untouched; other scheduled operations retain their own groups.
A missing selected row fails at step zero, and an empty group advances no
centers or velocities.

## Force-free drift

For each selected row, force-free integration applies

    x_new = x + dt*v
    v_new = v

It still evaluates forces and potential energy at the actual coordinates.
It ignores the forces for its velocity update; it does not replace them by
zero. This is useful for prescribed moving or stationary wall particles
whose reaction forces must remain measurable. Without other velocity
operations, selected velocities remain exactly unchanged.

Forces must still be computable and finite. Force-free drift does not repair
an invalid overlap or bypass force evaluation. Applied fields can do work
along a prescribed trajectory, so potential plus kinetic energy need not
be constant. No automatic extended-energy column is supplied.

## Displacement limit and event count

For maximum displacement d and current dt, each selected half kick first
forms candidate=v+dt*F/(2*m). If its speed exceeds d/dt, the candidate is
scaled toward zero along its direction. The initial capped velocity drives
x_new=x+dt*v. Forces are refreshed after native coordinate operations, then
the final force half kick is capped again. A cap does not change the physical
force or force virial. Pressures can remain large for strongly repulsive
configurations even when displacement is bounded.

max_displacement is a nonnegative native length. Zero stops the selected
integration drift, counting any nonzero candidate that must be removed.
Negative distances are rejected. The cap applies to this integrator's drift;
other coordinate or velocity operations retain their separate effects.
When no cap is active, the physical update is ordinary velocity Verlet to
rounding. An active cap changes kinetic energy and generally prevents
microcanonical energy conservation. No automatic extended-energy or heat
ledger is exposed.

displacement_limit_events(frame) returns the integer cumulative number of
selected half-kick velocity resets. A single owner can count twice in one
MD step. The initialized frame starts at zero. The count is diagnostic;
it does not enter forces or cause later clipping by itself.

Ordinary finite squared-speed comparisons and scaling follow the source
floating-point cutoff convention. Exact component products retain kick
expressions until clipping, and a scaled dimensional fallback handles
unrepresentable squares or squared ratios. This can preserve valid capped
motion when source arithmetic overflows or underflows. Hard-cutoff event
classification can depend on rounding at its boundary. Output centers and
velocities must remain finite. max_atoms defaults to one million for both
integrators.

## Phase and continuation

The portable phases matterweave.force-free-v1 and
matterweave.displacement-limit-v1 retain parameters, owner count,
completed-step count, limit-event history and half-step flag. They use no
random stream. Only completed half=0 states can be restarted; internal
midpoints have half=1. The initialized frame already contains its owner count.

A retained algorithm carries its history while selections, timestep, resource
bounds or displacement limit change. Each new dt immediately sets that stage's
speed cap. Leaving an algorithm and later re-entering it creates a new segment.
Source nve/limit resets its scalar count at each run initialization; native
keeps its count over a continued segment and across checkpoints. The
benchmark records source reset offsets explicitly for protocol comparisons.

Native checkpoints reconstruct the algorithms without input files and retain
cached velocity-dependent force phase, independent charge state and embedded
protocol progress. Coordinate output starts fresh integration and does not
retain the original counter or protocol. Generic user CustomIntegrator
callbacks retain their original callback needs.

These paths support fixed-cell points with native force models. Radii,
quaternion bodies, RATTLE and simultaneous NVT/NPT or another Langevin bath
are rejected. Selections have fixed membership per configured stage. Source
rRESPA, dynamic groups and distributed execution are not represented.

## Input, examples and references

```json
{"integrator": {"style": "force_free", "particles": [0,1]}}
```

```json
{"integrator": {"style": "displacement_limited",
                "max_displacement": 0.01, "particles": [0,1]}}
```

See the [force-free input](../examples/force_free.json),
[limited input](../examples/displacement_limited.json) and
[trajectory/force/count runner](../examples/verlet_controls.py). Both examples
retain actual field and spring forces. The force-free example keeps its
supplied velocities; the limited example records its velocity reset count.

References at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026)
are the source [nve/noforce manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve_noforce.rst) and
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_noforce.cpp), plus the
[nve/limit manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve_limit.rst) and
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nve_limit.cpp). Drift/kick order, selection,
preserved force output, speed cutoff and per-half-kick count follow source.
Native extends numerical range and portable parameter/count continuation.

The [benchmark](../benchmarks/verlet_controls.py) and
[raw results](../benchmarks/results/verlet-controls/results.json) include
32 force-free and 64 limited source trajectories (864 frames), crossing
four force families, cells, groups, timesteps and two positive caps where
applicable. All 64 limited trajectories reproduce every source scalar count.
Twenty-four closed force-free controls and twenty-four 100-digit clipped
recurrences check independent motion and event counts. Four 500-digit range
checks and three actual source range audits are separate from matched
trajectories. Native charge/force/coordinate controls, segment transitions
and matched source timestep protocols exercise complete physical/count
continuation.
