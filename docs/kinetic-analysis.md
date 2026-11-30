# Selected kinetic energy, temperature and tensor

`kinetic_analysis` measures translational kinetic energy and temperature
for selected particles and Cartesian components. It can remove a supplied
streaming velocity and the selected group's mass-weighted center velocity.
It uses the standard library and reads the current State snapshot.

```python
from matterweave import kinetic_analysis

lab = kinetic_analysis(state)
thermal = kinetic_analysis(state, ids=(0, 2), remove_com=True)
partial = kinetic_analysis(state, axes=(1, 0, 1), extra_dof=0.)
flow = kinetic_analysis(state, bias=streaming_velocities, remove_com=True)
print(thermal.energy, thermal.temperature, thermal.tensor)
```

The [example](../examples/kinetic_analysis.py) measures a two-mass fixture
or a native JSON state:

```sh
python3 examples/kinetic_analysis.py --remove-com --out kinetics.json
python3 examples/kinetic_analysis.py --input fluid.json --axes 1 0 1
```

## Velocity selection and observables

`ids` selects known, distinct particle IDs; None selects all. Optional
`bias` supplies one finite Cartesian streaming velocity per primary
particle. The bias is subtracted first. With remove_com=True, the selected
group's mass-weighted remaining center velocity is then subtracted.
Finally, disabled Cartesian components are set to zero.

The three `axes` flags accept booleans or integer zero/one values. With
dimension=3, all three are enabled by default. dimension=2 defaults to
x/y and disallows an enabled z component. This dimension controls the
observation and its degrees of freedom; it does not change State or the
integrator's dimensionality. All-zero flags give zero kinetic moments.

For these selected thermal velocities u, the kinetic tensor is

    K_ab = sum(m_i u_ia u_ib)
    energy = trace(K)/2
    temperature = trace(K)/(degrees_of_freedom * boltzmann)

The tensor order is xx, yy, zz, xy, xz, yz. It has energy units and does
not include the energy's one-half factor. Cross components vanish when
either direction is disabled. Spheres and ellipsoids contribute their
translational mass and velocity; spin energy is measured separately by
the existing finite-body state and rotation functions.

`KineticAnalysis` returns selected ids, axes, center_velocity (after the
explicit streaming bias, before component selection), thermal_velocities
in primary order, degrees_of_freedom, energy, temperature and tensor.
Rows outside the selected group are zero. center_velocity is zero when
COM removal is disabled. Empty selections yield zero observables.

## Degrees of freedom and units

Let nper be the number of enabled components, d the dimension, and N the
selected population. The source-compatible count is

    degrees_of_freedom = nper*N - (nper/d)*(extra_dof + constraint_dof)

Default extra_dof=d follows LAMMPS compute temp, temp/com and temp/partial.
It is an explicit observation convention: default laboratory velocities
still include bulk motion. COM removal does not subtract another d on top
of this default. Set extra_dof=0 to retain all component degrees of freedom,
or provide a finite fractional or negative value for a custom adjustment.
A zero count gives temperature zero while retaining the measured tensor
and energy. A negative count for a nonempty group is rejected.

constraint_dof defaults to State.removed_dof for the full group. If State
contains constraints and a partial group is requested, supply that group's
constraint_dof explicitly; global metadata does not identify which
constraints belong to a subgroup. The count is nonnegative and can be
fractional. Both constraint and extra removals are distributed across the
enabled components as in source temp/partial. Explicit streaming fields
do not infer additional lost degrees of freedom.
An empty group contributes zero constraints automatically.

boltzmann defaults to one, yielding temperature in energy units for native
reduced-unit masses and velocities. A positive explicit value changes the
temperature conversion without changing the energy or tensor. All kinetic
inputs must otherwise use consistent native units. This function's default
extra_dof follows source computes; the existing `kinetic_temperature`
helper retains its documented default extra_dof=0.

This is a snapshot measurement. It does not install a thermostat bias,
change pressure control or modify velocities. Repeated calls read the
current population, so no cached population or source dynamic/dof toggle
is required. Default max_atoms=1000000 bounds the selected group.

## Numerical conventions and validation

Definitions follow the pinned
[temp manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp.rst),
[temp/com manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_com.rst),
[temp/partial manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_partial.rst),
and corresponding [base](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp.cpp),
[COM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_com.cpp)
and [partial](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_partial.cpp)
implementations. KOKKOS variants use the same scalar multiplication order
and degree-count conventions. SHAKE constraint counts were checked against
[fix_shake.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/RIGID/fix_shake.cpp).

The native moment multiplies mass and two velocity components through
their binary mantissas and exponents. Source scalar computes square
velocities before applying mass, so they can lose range even when their
own tensor remains finite. Two separate audits retain these source scalar
underflow/overflow cases with mass/speed 1e200/1e-200 and 1e-200/1e200.
Native keeps both scalar and tensor finite. COM subtraction uses velocities
relative to an anchor to preserve thermal motion after large common boosts.
The energy sum and temperature divisions also avoid requiring twice the
total energy or a large intermediate denominator to be representable.
The [momentum correction checks](momentum.md) additionally verify COM
centering with independently stored velocities at 1e150 and 1e-150, and
opposite velocities whose unweighted difference overflows.

The [benchmark](../benchmarks/kinetic_analysis.py) archives source inputs,
raw output and [results](../benchmarks/results/kinetic-analysis/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.kinetic_analysis --lmp /path/to/lmp \
  --out benchmarks/results/kinetic-analysis
```

Matched controls cover all eight component masks, COM and laboratory
measurements, default and explicit extra degrees, selected groups, point/
sphere/body/mixed states, skew cells, two dimensions and actual source
SHAKE constraint counts. Independent 100-digit moment equations include
explicit streaming fields combined with COM and component removal. Closed
two-mass results check the energy factor and tensor order. Twelve native
ensemble continuations preserve every measured field exactly.

[Flow temperature helpers](flow-thermal.md) use a prepared State and CellFlow
model to sample streaming, observe thermal motion and rescale selected thermal
velocities. They do not add a potential style or install a thermostat.
