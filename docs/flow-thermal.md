# Temperature and rescaling in a prescribed flow

flow_velocity_bias samples the streaming field of a CellFlow model at a
State's current positions. flow_kinetics removes that field before measuring
translational temperature, energy and the six-component kinetic tensor.
flow_temperature_rescaling changes only selected thermal velocities while
retaining the prescribed flow; rescale_flow_temperature returns only the
corrected State.

```python
from matterweave import CellFlow, flow_kinetics, flow_temperature_rescaling

flow = CellFlow(axial_rates=(.02,-.01,-.01),
                shear_rates=(.015,-.007,.011))
thermal = flow_kinetics(state, flow, remove_com=True)
scaled = flow_temperature_rescaling(state, flow, .03, remove_com=True)
new_state = scaled.state
```

These are explicit snapshot operations. They do not install a thermostat,
change a cell, advance time or alter the original State. A cell operation
that remaps positions leaves velocities unchanged; its presence alone does
not imply that those velocities contain the streaming field being removed.
Finite particle spin, orientation and rotational energy are excluded from
this translational measurement and retained unchanged by rescaling.

## Streaming field and selections

For the row-vector gradient G=flow.velocity_gradient, the streaming velocity
is u=x_primary*G+origin_velocity. By default origin_velocity is minus one half
of the three axial length rates, -(.5*Lx*Gxx,.5*Ly*Gyy,.5*Lz*Gzz), matching
centered source box deformation. Supply an explicit three-vector to use a
different lower-origin velocity; (0,0,0) anchors the field at the native origin.

wrapped=True uses primary-cell representatives along periodic lattice axes,
matching the source temperature compute. Open directions remain unwrapped.
wrapped=False uses continuous unwrapped coordinates; translated copies can
then have different streaming velocities. Triclinic wrapping, contractions
and the default origin cancellation use fractions before final conversion.
This retains finite fields when intermediate cell rates or fractional
coordinates alone would overflow. The required sampled velocities must
remain finite and representable.

ids selects known owners independently of the cell operator's coordinate
remapping group. Bias rows retain full State storage order and are zero
outside this selection. All four functions accept one-pass ID iterators.
max_atoms bounds the selected owner count. A current cell and CellFlow model
are required; no reference clock or external input file is consulted.

flow_kinetics returns [KineticAnalysis](kinetic-analysis.md), with axes,
remove_com, dimension, extra_dof, constraint_dof and boltzmann using that
analysis's conventions. The default extra removal is dimension, matching
source temperature DOF. Optional COM removal happens after removing flow.
Partial constrained groups require their explicit constraint DOF. Tensor
order is xx,yy,zz,xy,xz,yz without the energy's one-half factor. Thermal rows
are zero outside selected owners and inactive axes. Existing
[spatial profiles](profile-kinetics.md) can use flow_velocity_bias as their
explicit bias input to combine flow subtraction with local bin means.

Rescaling returns [TemperatureRescaling](temperature-scaling.md), including
before/after observations, factor and new immutable State. Selected active
velocities become bias+optional_COM+factor*thermal_velocity; inactive axes
and unselected owners remain unchanged. Positive target temperature requires
measurable nonzero current thermal motion. Target zero is supported; no
velocities are invented from an initially zero field. Other physical State
metadata remain unchanged. These helpers accept the current State rather
than an integrator's hidden continuation state.

## Source conventions and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[temp/deform manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_deform.rst),
[compute_temp_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_deform.cpp),
[fix deform](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_deform.rst) and
[fix_deform.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_deform.cpp),
[velocity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst) and
[velocity.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp).
The KOKKOS and electron-model temperature bias expressions were inspected
in [KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/compute_temp_deform_kokkos.cpp) and
[EFF](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EFF/compute_temp_deform_eff.cpp).

The [benchmark](../benchmarks/flow_thermal.py) and
[raw controls](../benchmarks/results/flow-thermal/README.md) compare 384
source controls and 576 actual temperature/tensor observations. They span
eight gradients, two cell geometries, all/selected owners, primary/translated
coordinates, plain/partial/COM internal temperature and optional source
velocity scale with bias restoration. True axial rates initialize source
cell rates correctly for these zero-step measurements. Both reference
streaming and native fields use each snapshot's actual current cell.

Ninety-six independent 100-digit moment/rescaling controls check the law.
Two range controls cover overflowing cell-rate/origin cancellation and
fractional coordinates. The first includes an actual source audit with
positive DOF: an owner at the cell midpoint has exact streaming velocity
zero despite a nonrepresentable intermediate length rate. Source returns
nonfinite thermal observations; Native returns zero streaming and the finite
analytic temperature. This range extension is separate from agreement gates.
Source files and executable remain unchanged.

Twenty-one native geometry/bath/protocol controls produce 261 thermal
observations and 30 exact complete checkpoint continuations, including
pressure output disabled and deleted original inputs. Unit tests check
unchanged State metadata, finite-body observations and the recent cell
models' public wildcard exports. Maximum source kinetic error is 1.39e-16,
rescaled velocity error 1.12e-16 and laboratory energy error 6.94e-17.
Independent moment/rescaling error is below 1.12e-16.

[Flow-aware temperature control](flow-temperature-control.md) adds the
flow_temperature_control style with embedded control and flow specifications,
optional wrapped/origin choices, and a saved absolute-step offset.
