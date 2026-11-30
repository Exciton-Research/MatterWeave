# Berendsen pressure coupling

BerendsenPressure relaxes selected orthogonal cell lengths after each ordinary
integration step. It follows source fix press/berendsen and composes with
NVE, Nose-Hoover NVT or Langevin dynamics, including finite spheres/bodies.

```python
from matterweave import BerendsenPressure

control = BerendsenPressure(.05, damping_time=.2, modulus=1.)
# Add control to the potentials passed to scalar or NumPy dynamics.
```

For every active axis a, the source law is

    lambda_a = [1 + dt*(P_current,a - P_target,a)/(tau_a*K)]**(1/3)
    L_new,a = lambda_a * L_old,a

K is the positive modulus, default 10, and tau is a positive damping time.
Negative pressure targets are allowed. The cube-root exponent remains 1/3
when only one or two dimensions are controlled. Velocities, particle radii,
semiaxes and angular momenta are not rescaled by this operation.

Global mechanical pressure uses all owners' translational kinetic moments
and the integration virial, independent of the dilation selection. couple
accepts xyz, xy, xz, yz or none. Coupled diagonal pressures are averaged;
coupled targets and damping times must agree. axes selects distinct x/y/z
lengths, all of which must be periodic. Triclinic cells are rejected, matching
the source restriction. Inactive open directions retain their lengths.

```python
control = BerendsenPressure(.02, .2, axes=('x','y'), couple='xy',
                            final_pressure=-.03, ramp_steps=12)
control = BerendsenPressure(0., .2, couple='none', axis_controls=(
    ('x',.02,-.03,.2), ('y',.01,.04,.3), ('z',.03,.03,.4)), ramp_steps=12)
```

axis_controls contains axis, initial pressure, final pressure and damping
rows covering every active axis. A uniform final_pressure or changing axis
target requires positive ramp_steps. Targets use the destination step,
start_step and the saved protocol step_offset; fractions clamp at the ramp
end. Protocol boundaries and checkpoint continuation preserve this clock.

## Dilation, origin and integration phase

All centers normally rescale in the native zero-origin cell. Setting
dilate_particles selects owner IDs to rescale. The source box expands about
its center, moving its lower origin. In a zero-origin representation,
selected coordinates become lambda*x, while an unselected coordinate becomes
x+(lambda-1)*L_old/2. This origin shift preserves the matched source primary-cell
partial-dilation relative positions. Native retains continuous unwrapped
coordinates for unselected owners. It does not reconstruct source image
counters using the resized cell: an unselected owner initially one lattice
vector away therefore has a different source unwrapped representative.
An actual translated-owner source audit records this convention explicitly.
Velocities and finite particle dimensions remain unchanged.

The operator runs after the final velocity/thermostat update, in its listed
order among end-of-step controls. The force, energy and virial retain the
actual evaluation made before cell remapping. The next step's first kick
uses that force cache. Reported pressure combines the cached virial and
current velocities with the new cell volume. Recomputing force or energy
immediately after remapping would change the source integration algorithm.
Native checkpoints therefore save and restore the complete cached phase.
These observed energies need not equal fresh energies at the displayed
post-remap coordinates. The operator does not provide a conserved extended
energy or exact NPT fluctuation sampling.

response(state, evaluation, dt) returns a BerendsenPressureResponse containing
the new state, uncoupled/coupled pressure, target and dilation diagnostics.
apply returns only its state. Products and pressure contractions combine as
fractions before final conversion; a stable near-unit dilation increment
retains finite partial-origin displacements even when the displayed dilation
rounds to one. Required pressure diagnostics, positive dilation/cell volume
and final coordinates must be finite and representable. A nonpositive volume
factor fails before changing the original immutable state. max_atoms bounds
owners and dilation selection, default one million.

## Input, continuation and scope

```json
{"style":"berendsen_pressure", "pressure":0.05,"damping_time":0.2,
 "modulus":1,"axes":["x","y","z"],"couple":"xyz",
 "dilate_particles":[0,1]}
```

Place the control in potentials, using a separate thermostat/nvt block when
needed. One end-of-step cell control is allowed. Nose-Hoover NPT, custom or
registered integrators and RATTLE constraints cannot share box control with
this operator. Ordinary existing pair cutoffs and minimum-image restrictions
still apply as the cell changes. Fixed absolute external-reference objects
retain their native coordinate definitions; no external reference geometry
is inferred or moved.

Scalar and NumPy engines update their output cell every step. Supported
trajectory writers and CLI volume/density columns use that current cell.
Pressure observation is optional; the cached integration virial is retained
even when pressure=False. Point, sphere and ellipsoid physical checkpoints
need no original inputs. See the [point input](../examples/berendsen_pressure.json),
[body input](../examples/berendsen_pressure_body.json) and
[runner](../examples/berendsen_pressure.py).

## Source conventions and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[pressure-coupling manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_press_berendsen.rst),
[temperature manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp.rst),
[fix_press_berendsen.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_press_berendsen.cpp),
[compute_temp.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp.cpp), and
[KOKKOS pressure fix](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_press_berendsen_kokkos.cpp).
The KOKKOS variant derives its settings from the same base fix. Parent source
was not changed.

One-owner isotropic source controls have a specific scalar-temperature
convention: default subtraction of three degrees of freedom leaves zero DOF,
so its scalar kinetic pressure contribution is zero. Native uses the same
mechanical kinetic-pressure definition as its pressure tensor for every owner
count. Two actual source audits preserve this difference. Setting the source
pressure fix's temperature compute extra/dof to zero restores agreement.
This is recorded separately from ordinary multi-owner trajectory comparisons.

The [benchmark](../benchmarks/berendsen_pressure.py) and
[raw controls](../benchmarks/results/berendsen-pressure/README.md) compare
2,496 matched source frames across coupled/independent/selected axes, constant
or ramped pressure, free/Morse forces, full/partial dilation, damping/modulus
and timestep choices. Independent 100-digit laws and a 500-digit dimensional
limit check remapping and finite increments. Eighteen native geometry/bath/
observation controls and three deleted-input protocols complete 222 exact
checkpoint continuations, including all source-matched native trajectories.

[Prescribed cell deformation](cell-deformation.md) uses style cell_deformation
for constant axial/tilt velocity or true rates, optional group coordinate
remapping and exact cached continuation across changing geometry and dt.
