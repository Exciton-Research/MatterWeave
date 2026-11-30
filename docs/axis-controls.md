# Individual pressure targets and damping for selected axes

`AxisNPT` accepts `axis_controls` rows `(axis,P_start,P_stop,P_damp)`.
Omitted axes keep the common pressure/ramp/damping settings. Every row
must name a selected periodic axis. Coupled axes must have identical
initial/final targets and damping, including any inherited values.

```python
from matterweave import AxisNPT

bath = AxisNPT(.2, .001, .2, .7, axes=('x','y'),
               axis_controls=(('x',.001,.003,1.),('y',-.001,-.001,2.)),
               ramp_steps=1000)
```

```json
"npt":{"mode":"axes", "temperature":0.2, "pressure":0.001,
       "tdamp":0.2, "pdamp":0.7, "axes":["x","y"],
       "axis_controls":[["x",0.001,0.003,1.0],["y",-0.001,-0.001,2.0]],
       "ramp_steps":1000}
```

A changing axis target requires `ramp_steps`, even with constant temperature
and no common pressure ramp. `pressure_targets(step)` returns all three
normal targets at a nonnegative absolute step. Inactive lengths stay fixed.
Targets and their ramp progress survive protocol and checkpoint transitions.

## Piston masses and conservative loading

Each selected piston uses `W_a=(N+1)*T_initial*P_damp_a^2`. Coupled axes
share rate and mass. Its thermostat measures `sum_a W_a*g_a^2`; its chain
uses the fastest selected pressure damping, as in the reference setup.
The existing partial-axis MTK convention and particle thermostat remain
unchanged. With empty `axis_controls`, old shared-target calculations keep
their original operation order and checkpoint behavior.

Individual normal stress targets use the source's reference-cell strain
work, not an assumed volume potential for arbitrary unequal pressures.
Let `P_h` be the mean active target, `L_a0` and `V0` the stage's reference
lengths/volume. The external piston work is

```text
F_dev_a = V0*(P_a-P_h)*(L_a/L_a0)^2, for active axes; zero otherwise
external drive_a = P_h*V + F_dev_a
U_external = P_h*V + sum_a F_dev_a/2
```

The same fractional strain is applied to coupled axes. Constant-target
extended energy adds `U_external`, the individual piston kinetic energies
and particle/piston bath energies. Ramps report no conserved extended
energy. The reference box is embedded in checkpoint chain state, including
step-zero checkpoints and ramped runs. It is restored before continuing,
rather than resetting to the checkpoint's current dimensions.

Point particles, rotating spheres and ellipsoids use these settings through
their existing integrators. Open inactive directions remain supported.
This extension does not add selective tilt pistons, dilation groups,
arbitrary fixed points or constrained pressure dynamics.

## Validation

The [benchmark](../benchmarks/results/axis-controls/README.md) checks all
14 selection/coupling choices with constant and ramped individual controls,
plus partly periodic cases with chains and subloops. All 30 trajectories
match unchanged source LAMMPS with MTK disabled and restart exactly.
Native extended energy converges at second order with MTK both off and on.
The documented partial-axis MTK difference still applies when it is enabled.
Tests additionally verify analytic piston kicks, external reference work,
coupling rejection, shared-target limits, and exact continuation from both
step zero and an intermediate frame for point, sphere and ellipsoid runs.

Manual and source references consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
[`doc/src/fix_nh.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
(`x/y/z`, `Pstart/Pstop/Pdamp`, coupling), and `src/fix_nh.cpp`
(`compute_press_target`, `compute_sigma`, `compute_deviatoric`,
`nh_omega_dot`, individual `omega_mass`, piston thermostat frequencies).
