# Pair-center temperature and core/shell rescaling

`core_shell_kinetics` measures translational temperature using the common
mass-center velocity of each explicit core/shell pair. Unpaired ions use
their own velocities. Internal pair motion remains separate from the
thermal observation. Companion functions rescale pair-center motion while
preserving internal motion and all other State metadata.

```python
from matterweave import core_shell_kinetics, core_shell_temperature_rescaling

pairs = ((0, 1), (2, 3))
result = core_shell_kinetics(state, pairs)
scaled = core_shell_temperature_rescaling(state, pairs, target=.2)
print(result.temperature, result.tensor, result.internal_energy)
print(scaled.factor, scaled.after.temperature)
```

Pairs contain distinct persistent IDs and are disjoint. Their ordering
identifies core/shell roles but does not affect the mass-center formulas.
Explicit IDs replace source bond/group inference: pass the intended pair
bonds from imported data, or supply them directly. All pair IDs must be
known, including pairs outside the observed selection. The default
max_atoms=1000000 and max_pairs=1000000 bound selected IDs and pair input;
inner pair rows consume at most three entries before rejecting a wrong
width.

Select owners through ids, with all owners selected by default. A group
must include both members of every pair it intersects; incomplete pairs
raise ValueError. Pairs entirely outside the selection contribute nothing.
Unpaired selected owners remain ordinary ions. Empty selections return
zero observables. Coordinates, periodic images and intrinsic sphere/body
shape/spin do not enter this translational observation.

## Definitions, tensors and degrees of freedom

For a core/shell pair with masses m,n and velocities v,w,

    pair_velocity = (m*v+n*w)/(m+n)
    pair_thermal_energy = (m+n)*|pair_velocity|**2/2
    internal_energy = (m*n/(m+n))*|v-w|**2/2

Every selected pair owner uses pair_velocity for its thermal tensor and
energy; an unpaired owner uses its actual velocity. Kinetic tensors are
ordered xx,yy,zz,xy,xz,yz and exclude the energy's factor of one half.
The result's tensor uses these thermal velocities. laboratory_tensor,
also available as source_tensor, uses the original particle velocities.
The latter matches the current source implementation's vector output.
The six-component tensors, internal energy, bias velocities and the
underlying KineticAnalysis are retained in CoreShellKinetics.

The default three-dimensional number of degrees of freedom is

    dimension * (selected_owner_count-selected_pair_count)
      - extra_dof - constraint_dof

Default extra_dof=dimension follows source temperature conventions.
Use zero to remove no additional translational degrees of freedom.
constraint_dof follows [kinetic analysis](kinetic-analysis.md): a full
State uses its removed_dof by default, while a constrained partial group
requires an explicit count. These are additional removals beyond the
pair internal degrees of freedom. Negative final counts raise ValueError;
a zero count returns zero temperature. Temperature is twice thermal
energy divided by degrees of freedom and boltzmann (default 1).

Set dimension=2 to observe x/y motion and remove two internal degrees
of freedom per selected pair. The excluded z velocity remains unchanged
by rescaling. Returned thermal velocity rows are zero on inactive axes
and outside selected IDs. bias_velocities contain each selected pair's
original velocity minus its complete three-component pair velocity;
the identity original=thermal+bias therefore applies on active axes.
Internal energy follows the active dimension. A laboratory boost changes
thermal energy but leaves internal pair motion unchanged within rounding.

## Snapshot rescaling and continuation

core_shell_temperature_rescaling returns TemperatureRescaling with the
corrected State, target, factor and before/after CoreShellKinetics.
rescale_core_shell_temperature returns only the corrected State.
For a pair, both owners receive the same velocity increment
(factor-1)*pair_velocity. This preserves their relative velocity, including
when their masses differ. Unpaired selected velocities are multiplied by
factor. Unselected owners, inactive axes, spin, orientation and other
metadata remain unchanged.

A positive target requires nonzero current pair-center temperature.
Target zero removes center motion without generating velocities. An
empty group stays unchanged. The corrected observation is recomputed;
unresolvable positive target motion raises ValueError. Input pair/ID
iterators are consumed once and normalized before the second observation.

These functions analyze or correct a snapshot. They do not install a
trajectory thermostat. The separate [Drude bath](drude-baths.md) supplies
independent center/internal stochastic thermalization when that model is
wanted. Observations and snapshot corrections applied to restored State
snapshots continue exactly after a trajectory checkpoint.

The [Python example](../examples/core_shell_kinetics.py) reads an optional
native JSON input, reports both tensor conventions and can write the
rescaled velocities:

```sh
PYTHONPATH=. python3 examples/core_shell_kinetics.py --pair 0 1 --pair 2 3 --target .2
```

## Source references and numerical conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [temp/cs manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_cs.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/CORESHELL/compute_temp_cs.cpp)
- [adiabatic core/shell model](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Howto_coreshell.rst)
- [velocity bias options](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/velocity.rst)
- [velocity rescaling](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/velocity.cpp)

Source scalar temperature removes internal pair motion. Its vector
instead uses raw particle velocities, despite the manual's description
of a pair-center tensor. Native exposes both conventions explicitly.
The source subtracts the number of all globally declared shells from
its degrees of freedom, even when their pairs are outside the compute
group; native counts only complete selected pairs. Source accepts
incomplete selected pairs and can accept ambiguous multiple cross-group
bonds; native requires explicit disjoint pairs and complete selections.

Source pair velocities form raw m*v sums and m+n, then recover a thermal
velocity by subtracting internal velocity from the original. Native uses
a dimensional mass mean directly, retaining small centers amid large
internal velocities and finite means when m+n overflows. Internal energy
uses factored reduced-mass products; an intermediate reduced mass need
not fit separately. Final unrepresentable velocities, bias velocities,
kinetic moments, energies or temperatures raise ValueError.

The [validation archive](../benchmarks/results/core-shell-kinetics/README.md)
retains matched source temperatures, laboratory tensors, rescaled owner
velocities and trajectories, raw decks/output, separate tensor/selection/
range audits, 100-digit checks, closed energy decompositions and twelve
exact ensemble continuations. Source rescaling explicitly uses velocity
scale with temp and bias yes; omitting bias yes also scales internal
motion and is a different operation.
