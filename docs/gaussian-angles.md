# Gaussian angular free energies

`GaussianAngles` / `gaussian_angles` implements the source `angle_style
gaussian` potential with typed molecular angles and positive Gaussian
components. It runs in the Python and NumPy engines, including rotating
particles, thermostats, pressure control and embedded continuation.

```python
from matterweave import GaussianAngles

angles = GaussianAngles(
    ((0, 1, 2, 1),),
    ((1, 0.4, ((0.0128, 0.375, 1.3962634015954636),
               (0.0730, 0.148, 2.1467549799530254))),))
```

Topology rows are `(i,j,k,type)`, with `j` the central atom. Coefficient rows
are `(type,temperature,components)`. Each component is `(A,width,center)`;
amplitudes and widths are positive, while centers are finite angles. Widths
and centers use radians. All parameters are finite. The source permits a
signed coefficient temperature; native input preserves that convention.
Zero temperature disables the angular energy and force.

For the angle `theta` between the two minimum-image arms,

```text
g_i = A_i/(width_i*sqrt(pi/2)) * exp(-2*(theta-center_i)^2/width_i^2)
U = -boltzmann*temperature*log(sum(g_i))
dU/dtheta = 4*boltzmann*temperature *
            sum(g_i*(theta-center_i)/width_i^2)/sum(g_i)
```

The coefficient temperature is fixed when defining the potential; it is
independent of instantaneous kinetic temperature or the thermostat target.
The model uses this density directly, without an inferred angular Jacobian
or a `sin(theta)` correction. Centers are not periodically wrapped.

`boltzmann=1` selects consistent reduced units. Set the Boltzmann constant
explicitly for dimensional input; for the pinned source, `real` uses
`0.0019872067` kcal/(mol K), and `metal` uses `8.617343e-5` eV/K. The parser
does not infer units. Source `Angle Coeffs # gaussian` rows contain
`type T count A1 width1 center1 ...`, with centers in degrees but amplitudes
and widths already in radians. `typed_coefficients('Angles','gaussian')`
converts only the centers and validates the component count.

## Stable energy and forces

Native evaluation computes logarithms of Gaussian weights, subtracts their
largest value, and normalizes the remaining exponentials. This avoids
underflow of narrow distributions and overflow of large prefactors.
The normalized weights give analytic angle derivatives and Cartesian forces;
the same arm forces supply the complete cell virial.

A single component is a harmonic angle with stiffness
`4*boltzmann*T/width^2`, plus the constant
`-boltzmann*T*log(A/(width*sqrt(pi/2)))`. The native expression retains that
identity even when the corresponding source exponential underflows.

Angles are measured with `atan2` of the normalized cross product and dot
product. There is no artificial minimum sine. Exactly collinear arms with
nonzero angular slope have an undefined Cartesian force and fail explicitly.
Stationary collinear limits use the analytic curvature and have zero center
force. Zero-length arms fail. Energies/derivatives outside the finite numeric
range fail explicitly. Coefficient component arrays are copied to immutable
tuples before simulation or checkpointing.

## Import and continuation

The [runnable import example](../examples/gaussian-angles.json) uses:

```json
"potentials": {
  "gaussian_angles": {
    "topology": "system",
    "lammps_coefficients": "gaussian",
    "boltzmann": 1.0
  }
}
```

`topology` can select imported angle types. Explicit native topology and
coefficient arrays are also accepted in either run-file form. Reading
coordinates does not infer angles or Gaussian components. Native protocols
and checkpoints embed all coefficients and the Boltzmann constant, so saved
continuation does not require the source JSON or molecular data file.

## Validation and source differences

The [benchmark](../benchmarks/gaussian_angles.py) and
[archived results](../benchmarks/results/gaussian-angles/README.md) retain 38
matched source controls and 182 frames, including single/two/three-component
mixtures, signed temperature, angular scans, NVE/NVT/NPT and `real`/`metal`
Boltzmann factors. Twenty-four independent 90-digit calculations verify
energy and angular slope. Twelve additional native point/sphere/body runs
include Langevin. Twenty-four continuations are exact, and NVE refinement
ratios approach four under timestep halving. Tests add all Cartesian/nine
affine derivatives, image winding, harmonic identities, stationary endpoints,
prefactor extremes, immutable coefficients and deleted-input protocols.

Four separate numerical audits retain unchanged source decks/output. The
source clamps sines below `.001`, suppressing forces near collinearity;
native forces match independent angular work. Source exponentials underflow
for a width-`1e-4` Gaussian away from its center, yielding nonfinite forces;
native energy remains finite near `799997.971` and its force matches the
harmonic identity. A prefactor-overflow audit also leaves native energy and
forces finite. These audits are separate from matched-source controls.

The consulted [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_gaussian.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/angle_gaussian.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The dimensional unit constants were checked in the pinned
[unit definitions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/update.cpp).
No parent source code is changed.
