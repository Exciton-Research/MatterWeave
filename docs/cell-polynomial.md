# Polynomial cell targets

CellPolynomial prescribes axial and shear displacements as finite polynomials
of an explicit elapsed time. It implements a reproducible subset of source
fix deform's variable style, with embedded coefficients and reference geometry.

```python
from matterweave import CellPolynomial

control = CellPolynomial.from_state(
    initial_state, axial=(('x',(.2,-.1,.03)),),
    tilt=(('xy',(.1,-.02)),), volume_axes=('y','z'))
```

Each row contains a component and one to sixteen finite coefficients. For
coefficients c1,c2,..., its target is reference+c1*t+c2*t**2+... . The
reference is the constant term. Axial names are x,y,z and shear names are
xy,xz,yz. Coefficients have units length/time**power; no lattice conversion
is inferred. No arbitrary expressions, callbacks or external files are saved.

from_state captures reference lengths, tilts, periodic directions and step.
The explicit constructor requires reference_lengths; run files capture their
initial cell when these are omitted. Optional volume_axes selects one/two
undriven axial dimensions and applies the
[reference volume/aspect law](volume-deformation.md). Unspecified components
retain their reference values. All references and coefficients remain
embedded in checkpoints after original run inputs are deleted.

Elapsed time is max(0,step+step_offset-start_step)*current_dt. Protocols
rebase step_offset to preserve the absolute step. A new stage first reports
the saved cell; its new clock applies at the first executed step. As with
[cell oscillation](cell-oscillation.md), changing dt recomputes the whole
step-based time using the current dt. This is explicit and differs from
summing previous timesteps. Matched source variables use step*dt with an
initial step of zero; arbitrary source variable definitions need not use
this same clock.

Horner evaluation and geometry contractions use exact fractions of the
stored binary coefficients and timestep. This retains finite dimensional
increments and cancellations whose individual floating-point products would
overflow or underflow. Final cell lengths, volume, increments and positions
must be finite and representable; axial collapse fails before returning a
changed state. Duplicate components, more than sixteen powers, missing
selected IDs and competing cell controls are rejected.

Coordinate remap x/none, selected particles, midpoint-origin conversion,
continuous unwrapped inactive coordinates and unchanged body sizes follow
[prescribed deformation](cell-deformation.md). The operation changes cell
geometry after integration while retaining cached force, energy and virial.
Point/sphere/body NVE, NVT and Langevin runs, pressure output on/off,
variable-dt protocols, YAML output and complete checkpoints are supported.
Another cell operator, Nose-Hoover NPT, custom/registered integration or
RATTLE cannot share cell control. Velocity-boundary remapping, automatic box
flips and general source variable/pressure expressions remain unsupported.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[fix deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst) and
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp), VARIABLE branches of apply_strain,
apply_volume and source's separate displacement/rate variables. The native
operator does not change velocities and does not consume a streaming-rate
variable. Matched source rate variables are analytic polynomial derivatives.

The [benchmark](../benchmarks/cell_polynomial.py) and
[raw controls](../benchmarks/results/cell-polynomial/README.md) compare matched
source displacement/rate variables across axial, shear and combined targets,
volume constraints, two cell geometries, full/partial/no remapping, free/Morse
dynamics and two timesteps. Independent 100-digit polynomial/affine maps and
range/cancellation tests check the law. Native geometry/bath controls and
deleted-input protocols check complete physical continuation.

The 224 matched controls contain 2,912 source frames; 85 independent controls
and 21 native geometry/protocol controls provide 254 exact checkpoint
continuations. Measured maxima are recorded in results.json.

[Piecewise linear schedules](cell-schedule.md) add the cell_schedule style
with common times, axial/tilt displacement rows, captured reference geometry
and optional volume_axes. Final target geometry is held after the last time.
