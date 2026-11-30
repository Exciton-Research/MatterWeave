# Cosine-flow temperature and viscosity

`cosine_flow_kinetics` measures a cosine velocity amplitude along x with
phase varying along Cartesian z, then removes that profile before kinetic
analysis. `cosine_viscosity` applies the explicit steady-response viscosity
formula to a measured or averaged amplitude.

```python
from matterweave import cosine_flow_kinetics, cosine_viscosity

flow = cosine_flow_kinetics(state)
print(flow.amplitude, flow.temperature, flow.vector)
eta = cosine_viscosity(flow.amplitude, acceleration=.01,
                       density=.5, length=state.cell.lengths[2])
```

For current z length L and selected owners,

    V = 2*sum(m_i*v_ix*cos(2*pi*z_i/L))/sum(m_i)
    bias_i = (V*cos(2*pi*z_i/L), 0, 0)
    thermal_v_i = v_i - bias_i

The fixed factor two follows source viscosity/cos. This is an ensemble
Fourier-amplitude estimator, rather than a discrete least-squares fit:
arbitrary sampled phases need not have mean cosine square 1/2. A perfectly
cosine-shaped input on uneven phases can retain thermal residuals after
subtracting the measured profile. No center-of-mass velocity is removed.
Laboratory motion contributes to the measured amplitude.

## Inputs and kinetic result

A current Cell is required; orthogonal and restricted triclinic cells
are supported. Coordinates use the Cell origin zero and its current z
length. Phase is periodic regardless of Cell periodic flags. Native
reduces z modulo L before forming the angle, preserving period equivalence
and avoiding raw 2*pi*z overflow. All three velocity axes contribute to
thermal kinetic energy; this API follows the three-dimensional flow model.

ids defaults to all owners. Explicit IDs must be known and unique;
max_atoms defaults to 1000000 and bounds candidate selections and their
iterators. extra_dof defaults to three and constraint_dof follows
State.removed_dof for whole-group analysis. A constrained partial group
requires its explicit constraint count. boltzmann defaults to one and is
positive. No additional degree of freedom is removed for the measured
cosine mode, matching the implementation. Invalid selections, negative
resulting degrees of freedom or unrepresentable requested moments raise
ValueError.

CosineFlowKinetics exposes amplitude, full-State-order bias and a thermal
KineticAnalysis record. Convenience properties include ids, temperature,
energy, tensor, degrees_of_freedom and vector. The six thermal tensor
components are xx,yy,zz,xy,xz,yz with no 1/2 factor; vector appends the
velocity amplitude as its seventh entry. Bias is zero outside selection.
Empty selection gives zero amplitude, temperature, tensor and bias.

Dimensional normalization handles total selected mass overflow and small
masses paired with large velocities. Final amplitude, bias and kinetic
moments must fit. Rotational motion, shape and spin do not enter this
translational observation, and the input State remains unchanged.

The returned bias can be passed explicitly to existing
[temperature rescaling](temperature-scaling.md). It is a prescribed bias
for that operation. Re-estimating cosine amplitude afterward can change
it on an uneven phase distribution, because the fixed-factor estimator
is not an orthogonal discrete projector. The source comparisons retain
both the corrected velocities and the newly recomputed profile.

## Viscosity scaling and units

cosine_viscosity(V, A, density, length, conversion=1) returns

    eta = density*A*length**2/(4*pi**2*V)*conversion

V is finite and nonzero; acceleration A is a finite signed amplitude.
Density, length and optional unit conversion are finite and positive.
The returned estimate is signed and zero acceleration gives zero. Factors
are combined before rounding, so an intermediate length square, raw
product or quotient need not fit independently. Density and conversion
are explicit and are not inferred from potentially overflowing total mass
or volume.

This function performs algebraic scaling. A steady velocity response,
statistical convergence and extrapolation toward zero drive require a
suitable simulation and averaging window. The companion [cosine acceleration](cosine-acceleration.md) applies the
driving force. Analysis itself installs no thermostat or drive and does
not establish viscosity convergence from a short trajectory. Analysis of a restored frame uses its current
cell and reproduces amplitude, bias and kinetic moments exactly.

The [example](../examples/cosine_flow.py) accepts an optional run file:

```sh
PYTHONPATH=. python3 examples/cosine_flow.py
PYTHONPATH=. python3 examples/cosine_flow.py --acceleration .01 --density .5
```

## Source references and numerical conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [viscosity/cos manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_viscosity_cos.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MISC/compute_viscosity_cos.cpp)
- [periodic-drive definition](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_accelerate_cos.rst)
- [drive implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MISC/fix_accelerate_cos.cpp)

Source temperature uses 3N-extra_dof-fix_dof, including its default three
extra removals, despite the manual's displayed dim*N expression. Benchmarks
set compute_modify extra/dof to the matched explicit total extra/removal
count. Source vector calculation uses V from its most recent scalar
calculation; native computes a fresh amplitude and consistent scalar/vector
on each call. Matched source output requests the scalar before tensor and
amplitude entries. This avoids relying on stale/uninitialized source V.

Source mass accumulation, raw weighted products, bare thermal squares and
angle multiplication can overflow before finite results are formed. Empty
selection gives source V=0/0 while native returns zero. The independent
viscosity estimator combines dimensional factors to retain a finite answer
when direct source-variable arithmetic loses an early product.

The [archive](../benchmarks/results/cosine-flow/README.md) retains matched
source amplitudes, biased temperatures/tensors, explicit viscosity scaling,
profile-aware rescaling and unforced LJ trajectories, plus separate range
audits, 100-digit trigonometric formulas, closed phase distributions and
twelve exact ensemble continuation checks. The MISC source package was
compiled locally for these comparisons; accelerated kernels were not run.
