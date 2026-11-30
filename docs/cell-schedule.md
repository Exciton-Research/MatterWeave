# Piecewise linear cell schedules

CellSchedule prescribes axial and shear displacements at explicitly supplied
times. Between time points it interpolates linearly; after the last point it
holds the final geometry. It implements bounded, embedded schedules matching
source fix deform's variable style without requiring external expressions.

```python
from matterweave import CellSchedule

control = CellSchedule.from_state(
    initial_state, times=(0.,.012,.028,.04),
    axial=(('x',(0.,.2,-.1,.05)),),
    tilt=(('xy',(0.,.1,-.05,.025)),), volume_axes=('y','z'))
```

The common times sequence contains two to 4,096 finite values, starts at zero
and strictly increases. Each component row gives one finite displacement per
time, initially zero. Targets are the frozen reference component plus the
interpolated displacement. Axial names are x,y,z; tilt names are xy,xz,yz.
Unspecified components retain their reference values. Displacements use length
units and times use existing simulation time units, without lattice conversion.

from_state embeds reference lengths, tilts, periodic directions and step.
The explicit constructor requires reference_lengths and times. Run files
capture their initial cell when reference_lengths is omitted. Optional
volume_axes selects one/two undriven dimensions with the
[frozen volume and aspect-ratio law](volume-deformation.md). All schedule
points and references remain saved in checkpoints after input files are deleted.

## Clock, interpolation and remapping

Elapsed time is max(0,step+step_offset-start_step)*current_dt. Protocols
preserve the absolute step by rebasing step_offset. Changing the timestep
recomputes this step-based time using the current dt; it does not sum previous
timesteps. A stage first reports the saved cell and applies its new clock at
the first executed step. See [oscillation](cell-oscillation.md) and
[polynomial targets](cell-polynomial.md) for other laws using this clock.

Interpolation uses exact fractions of stored binary time/displacement values.
Time comparisons retain the complete integer clock, and finite dimensional
displacements remain available when a standalone interpolation fraction would
underflow. Held components avoid repeatedly remapping a rounding residue after
a plateau or the final time. Required cell lengths, volume, increments and
positions must remain finite and representable. Collapse is checked at the
executed target; an unused previous target under a changed timestep does not
invalidate a healthy current state.

Coordinate remap x/none, optional particles, midpoint-origin conversion,
continuous unwrapped inactive coordinates, unchanged finite body shape and
retained pre-remap force/energy/virial follow
[prescribed deformation](cell-deformation.md). Point/sphere/body NVE, NVT
and Langevin dynamics, pressure observation on/off, variable-dt protocols,
YAML geometry output and complete checkpoints use the embedded schedule.
Another cell operator, Nose-Hoover NPT, custom/registered integration and
RATTLE cannot share cell control. Velocity-boundary remapping, automatic
box flips and general source variable/pressure expressions remain unsupported.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[fix deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst),
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp), VARIABLE and volume branches,
[variable manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/variable.rst), and
[variable.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/variable.cpp), selected-branch ternary evaluation.
Matched source variables express the same interpolation using nested ternary
functions in step*dt; their separate rate variables contain the corresponding
segment slopes and zero after the last time. Native remap x/none leaves
velocities unchanged and does not consume a streaming-rate expression.

The [benchmark](../benchmarks/cell_schedule.py) and
[raw controls](../benchmarks/results/cell-schedule/README.md) compare axial,
shear and combined schedules, one/two volume dimensions, two initial cells,
full/partial/no coordinate remapping, free/Morse dynamics and two timesteps.
Independent 100-digit affine maps and range/held-state checks verify the law;
native geometry/bath controls and deleted-input protocols verify continuation.

The completed benchmark contains 224 distinct controls and 2,912 actual
source frames, 85 independent controls and 21 native geometry/protocol
controls, with 254 exact complete checkpoint continuations. Full observed
errors are retained in results.json.
