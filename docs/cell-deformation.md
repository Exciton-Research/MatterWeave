# Prescribed cell and shear rates

CellDeformation applies prescribed axial and tilt changes after every ordinary
integration step. It supports source fix deform's constant velocity, true
rate and [frozen engineering-rate laws](engineering-deformation.md), coordinate remap x or none, and optional selected-owner remapping.
The class does not implement the source command's other deformation styles,
velocity-boundary remapping or automatic box flips.

```python
from matterweave import CellDeformation

control = CellDeformation(
    axial_rates=(('x','vel',.2), ('z','trate',-.02)),
    tilt_rates=(('xy','vel',.07), ('yz','vel',-.03)))
```

Each row contains a component, rate style and finite signed rate. erate uses captured reference lengths,
as described in the engineering-rate guide. Axial
components are x,y,z; tilt components are xy,xz,yz. For vel, the component
increment is rate*dt in length/time units. For trate, a current component c
becomes c*exp(rate*dt), with rate in inverse-time units. A true-rate tilt
requires a nonzero initial/current tilt, matching the source restriction.
Duplicate or unknown components/styles fail explicitly. Native quantities
use their existing physical units; no lattice-unit conversion is inferred.

The operator updates every step using that step's actual dt. Constant rates
therefore continue across variable-timestep protocols without a hidden elapsed
time or reference-box clock. This incremental implementation can differ in
floating-point rounding from source's elapsed-time expression relative to a
run's initial cell. Axial lengths and cell volume must stay positive and
finite. Tilt values may have either sign and are retained without box flips,
corresponding to source flip no. Existing pair cutoff/face-height restrictions
remain active as the cell changes.

## Coordinate conventions and force phase

With remap='x', selected owners retain their fractional position under the
new restricted triclinic row vectors. Selection defaults to every owner;
particles supplies explicit IDs for source-style group remapping. With
remap='none', all owners retain their continuous unwrapped laboratory position,
expressed relative to the moving cell origin. Axial source changes expand or
contract around the old cell midpoint: an unremapped native coordinate
therefore receives half the axial length change. Tilt changes do not add
that origin shift. Unselected owners follow the same continuous-unwrapped
convention as [partial pressure dilation](berendsen-pressure.md); source
stored image-counter reconstruction is not inferred. Matched source controls
use primary-cell representatives without boundary crossings.

Velocities, radii, semiaxes, body quaternions and angular momenta are unchanged
by the affine cell operation itself. Ordinary dynamics and supported baths
still evolve those fields. The operation follows the final velocity/bath
update and preserves the actual pre-remap force, energy and virial cache,
matching source's end-of-step deformation phase. A displayed configuration
can therefore have a different fresh potential energy from its cached
integration energy. The next first kick and complete checkpoint continuation
retain that cache. Reported pressure uses the new volume.

response(state, dt) returns CellDeformationResponse with state and length/tilt
increments. apply returns the state. Fractional contractions and small
exponential increments combine before floating conversion, retaining finite
origin shifts even when an intermediate rate*dt or the displayed cell-length
change rounds away. Required final geometry, increments and coordinates must
be finite and representable. max_atoms bounds owners and selection, default
one million.

## Inputs and supported dynamics

```json
{"style":"cell_deformation", "axial_rates":[["x","vel",0.2]],
 "tilt_rates":[["xy","vel",0.07]], "remap":"x", "particles":[0,1]}
```

Place the control in potentials. Scalar and NumPy NVE, Nose-Hoover NVT and
Langevin support point, sphere and ellipsoid centers. One end-step cell
control is allowed; Nose-Hoover NPT, custom/registered integrators and RATTLE
constraints cannot share box control with this operator. Body orientations
stay in the laboratory frame; changing lattice vectors does not rotate them.
An initially orthogonal cell can acquire shear, and current geometry appears
in every physical frame, supported trajectory format and CLI volume/density
observation. Resolved protocols and checkpoints require no original files.

The [point input](../examples/cell_deformation.json),
[body input](../examples/cell_deformation_body.json) and
[runner](../examples/cell_deformation.py) use combined length and shear rates.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[deformation manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst),
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp), and
[domain.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/domain.cpp). Source controls explicitly use units box,
remap x/none, every-step updates and flip no. Native uses the documented
incremental constant-rate laws and continuous-unwrapped owner convention;
this is not general fix deform command compatibility.

The [benchmark](../benchmarks/cell_deformation.py) and
[archived controls](../benchmarks/results/cell-deformation/README.md) compare
3,328 matched source frames across axial/shear/mixed rates, initially
orthogonal/tilted cells, full/partial/no remapping, free/Morse interactions
and two timesteps. Thirty-two independent 100-digit affine maps and a finite
dimensional true-rate increment check cover geometry. Eighteen native
geometry/bath/observation controls and three deleted-input protocols complete
286 exact physical checkpoint continuations, including all source-matched
native trajectories.

[Volume-preserving deformation](volume-deformation.md) adds volume_axes
for one or two free dimensions, with initially captured reference lengths
and aspect ratio, supported baths and complete physical continuation.

[Periodic cell oscillation](cell-oscillation.md) adds the cell_oscillation
style with axial/tilt amplitude-period rows, captured reference geometry,
optional volume_axes and an explicit start_step/step_offset phase clock.

[Polynomial cell targets](cell-polynomial.md) add the cell_polynomial style
with axial/tilt coefficient rows, captured reference geometry, optional
volume_axes and the same explicit step-based clock.

[Piecewise linear schedules](cell-schedule.md) add the cell_schedule style
with common times, axial/tilt displacement rows, captured reference geometry
and optional volume_axes. Final target geometry is held after the last time.

[Constant velocity-gradient flow](cell-flow.md) adds the cell_flow style with
three axial_rates and three shear_rates, exact coupled exponential evolution
over each executed timestep, and the same x/none coordinate remapping.
