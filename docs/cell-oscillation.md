# Periodic cell oscillation

CellOscillation implements axial and shear targets from source fix deform's
wiggle style. Each component is its captured reference value plus
amplitude*sin(2*pi*elapsed/period). Signed amplitudes are lengths; periods
are positive times. Axial names are x,y,z and tilt names are xy,xz,yz.

```python
from matterweave import CellOscillation

control = CellOscillation.from_state(
    initial_state, axial=(('x',.2,.016),), tilt=(('xy',.1,.024),),
    volume_axes=('y','z'), particles=(0,1))
```

from_state embeds the initial lengths, tilts, periodic directions and step.
The explicit constructor instead requires reference_lengths and accepts
reference_tilts, periodic and start_step. Run files capture their initial
cell when reference_lengths is omitted. These references are saved in
checkpoints; later execution needs no original input files.

Each component can have a different amplitude and period. Optional
volume_axes selects one or two undriven axial dimensions, preserving the
reference volume and, for two free dimensions, their reference aspect ratio.
See [volume-preserving deformation](volume-deformation.md) for the law.
Cell lengths and volume must remain positive and finite. Collapse, repeated
components, missing selected IDs and competing cell controls fail explicitly.

## Clock and remapping

The phase uses elapsed=max(0,step+step_offset-start_step)*current_dt.
This is the source implementation's step-based clock. With a changed timestep,
phase uses the current dt for the entire step offset; it is not the sum of
previous timesteps. Protocols rebase step_offset to preserve the absolute
step, including saved interior and boundary states. A new stage first reports
the saved cell; its new clock applies at the first executed step. start_step permits an
explicit phase origin. Targets reset all cell components to the embedded
reference plus their declared oscillations; unspecified components retain
their reference values.

The implementation reduces rational cycles before evaluating sine. Exact
quadrants return 0 or +/-1, large integer clocks keep their residual phase,
and a short series retains finite amplitude-times-small-phase displacements
when the dimensionless sine would underflow. These improve numerical range
relative to source's direct double-precision sine argument. Final physical
cell lengths, increments and coordinates must remain representable.

Coordinate remap x/none, optional selected particles, unchanged finite body
shape/orientation, midpoint-origin conversion and continuous unwrapped
inactive coordinates follow [prescribed deformation](cell-deformation.md).
Velocities are unchanged by this cell operation. Integrators retain their
pre-remap force, energy and virial phase, including when pressure output is
disabled. Point/sphere/body NVE, NVT and Langevin trajectories, variable-dt
protocols, YAML geometry output and complete checkpoints are supported.

The operator updates every step. Native dynamics support neither source
velocity-boundary remapping nor automatic box flips, lattice-unit amplitude
conversion or source variable/pressure deformation expressions. Comparisons
use units box, flip no and primary-cell representatives without crossings;
translated source image-counter differences remain documented in the
[pressure guide](berendsen-pressure.md). Another cell operator, Nose-Hoover
NPT, custom/registered integration and RATTLE cannot share cell control.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[fix deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst) and
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp), WIGGLE branches of apply_strain,
apply_volume, and end_of_step's nsteps and current dt. Source finite-body
integrators receive the same remapped centers; no body-size dilation is
inferred.

The [benchmark](../benchmarks/cell_oscillation.py) and
[raw controls](../benchmarks/results/cell-oscillation/README.md) contain
224 matched configurations and 2,912 source trajectory frames, spanning
axial/shear/mixed oscillation, one/two volume dimensions, two initial cell
geometries, remapping, selected owners, free/Morse dynamics and two timesteps.
Eighty-four independent 100-digit sinusoidal affine maps and one extreme-range
control check the physical law. Eighteen native geometry/bath/pressure controls
and three deleted-input protocols provide 254 exact checkpoint continuations.
Maximum source position error is 7.11e-15, cell error 3.56e-15, force error
7.50e-16, and energy error 1.23e-15. Independent map error is below 5.56e-17.

[Polynomial cell targets](cell-polynomial.md) add the cell_polynomial style
with axial/tilt coefficient rows, captured reference geometry, optional
volume_axes and the same explicit step-based clock.
