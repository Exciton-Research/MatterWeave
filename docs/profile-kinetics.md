# Spatial flow profiles and thermal temperatures

`profile_kinetics` measures a mass-weighted spatial velocity field and
subtracts selected components of that field before computing thermal
kinetic energy, the kinetic tensor and global/per-bin temperatures.
It uses the standard library and the current State cell.

```python
from matterweave import profile_kinetics, deformation_velocity_bias

result = profile_kinetics(state, (4, 1, 1), streaming_axes=(1, 0, 0))
print(result.counts, result.mean_velocities)
print(result.temperature, result.tensor, result.array)

affine = deformation_velocity_bias(state, (.1, -.04, .02, .03, -.01, .02))
residual = profile_kinetics(state, (2, 1, 1), bias=affine)
```

The [example](../examples/profile_kinetics.py) analyzes two populated bins
or a native JSON state:

```sh
python3 examples/profile_kinetics.py --out profile.json
python3 examples/profile_kinetics.py --input flow.json --bins 4 1 1
```

This is a snapshot observation. It does not install a thermostat or
change a velocity, cell or integration method.

## Spatial bins and velocity fields

`bins=(nx,ny,nz)` partitions the current cell into equal fractional bins.
Periodic fractions are folded into [0,1); nonperiodic fractions outside
the cell are assigned to the nearest boundary bin. In a tilted cell,
bin faces follow the cell's tilted faces. Bin indices vary fastest in x,
then y, then z. Assignment rows contain zero-based bin indices, or -1
outside the selected group.

Only selected `ids` contribute to populations, mass-weighted means and
thermal moments. `streaming_axes` defaults to all three components.
An enabled flag removes that component's mass-weighted bin mean; a
disabled flag retains the particle's original velocity component. These
flags have a different role from kinetic_analysis.axes, which disables
the kinetic component itself. An all-zero streaming selection measures
the original kinetic motion while retaining spatial population data.

Optional `bias` supplies a prescribed velocity per primary particle,
subtracted before the bin averages are formed. This can remove an affine
deformation field before measuring residual local streaming. Reported
mean_velocities describe this residual field; bias_velocities retain the
total applied prescribed-plus-bin field in primary order. Unselected
bias rows and thermal velocities are zero.

Default dimension=3 retains all three thermal components. dimension=2
requires nz=1 and a disabled z streaming flag; z thermal velocity is zero.
Spheres and bodies contribute their translational mass and velocity.
The current cell and population are read on every call, including during
changing-cell trajectories.

## Global and per-bin degrees of freedom

Let d be dimension, N the selected population, Ns the number of streaming
components and B the total configured number of bins. Source conventions
give

    global_dof = d*N - extra_dof - constraint_dof - Ns*B
    bin_dof = (d - (extra_dof + constraint_dof)/N)*bin_count - Ns

Default extra_dof=d-Ns accounts for overall translation in the directions
whose local means were retained. Both adjustments can be supplied
explicitly. constraint_dof otherwise uses State.removed_dof for the full
group; a constrained subgroup needs its explicit constraint count.
An empty group contributes zero constraints automatically.

Every configured bin, including an empty one, counts in the global
streaming subtraction. A nonempty group with negative global_dof raises
ValueError, as source does. Global temperature is zero at zero global_dof,
while energy and tensor remain measurable. Per-bin temperature is zero
when the bin is empty or its bin_dof is nonpositive; the raw bin_dof is
still retained in the result. An empty selected group returns zero global
observables and zero bin temperatures.

For occupied bins with positive degrees of freedom, each temperature is
twice that bin's thermal energy divided by bin_dof and boltzmann. When
every bin is occupied and has positive degrees of freedom, summing bin_dof
times bin_temperature reproduces global_dof times global_temperature.
With empty or underconstrained bins that temperature identity can fail,
even when the formal sum of bin_dof matches the global count. The explicit
metadata preserves this source convention instead of silently substituting
the number of occupied bins. A finer grid can therefore make the scalar
temperature undefined even when local velocities are available.

boltzmann defaults to one, giving native temperature in energy units.
Energy and tensor use the same mass/velocity units and xx,yy,zz,xy,xz,yz
order as [kinetic analysis](kinetic-analysis.md). The tensor excludes the
energy's one-half factor. No volume or population normalization applies
to its components.

## Returned data and limits

`ProfileKinetics` contains bins, streaming_axes, assignments, counts,
mean_velocities, bias_velocities, bin_energies, bin_degrees_of_freedom,
bin_temperatures and a full `KineticAnalysis` in kinetics. Convenience
properties expose temperature, energy, tensor and degrees_of_freedom.
`.array` returns (count,temperature) rows in bin order, matching source
out bin. The native result retains both these rows and the kinetic tensor.
`kinetics.thermal_velocities` records all primary thermal rows.

Mass weights are scaled before averaging. Selected streaming velocities
are differenced about a local anchor before forming each mean, preserving
thermal motion under large common boosts. The kinetic calculation uses
factored products and stable temperature division.
The shared [centering checks](momentum.md) also preserve small independent
thermal rows alongside large canceling velocities.
Current fractional coordinates, relative streaming velocities and returned values must be
representable. Default limits are max_bins=100000 and max_atoms=1000000
selected particles. Bin counts are positive integers; invalid masks,
groups, bias arrays and excessive allocations fail clearly.

## Source and independent validation

Conventions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_profile.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_profile.cpp)
and [KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/compute_temp_profile_kokkos.cpp).
The global equation above follows the source code's d*N term; the manual's
displayed dim/N is a typographical error. Native wraps arbitrary complete
image offsets from unwrapped State coordinates before binning. Source
binning operates on primary coordinates already remapped by its domain.

The [benchmark](../benchmarks/profile_kinetics.py) retains raw source decks,
output, native fields and [results](../benchmarks/results/profile-kinetics/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.profile_kinetics --lmp /path/to/lmp \
  --out benchmarks/results/profile-kinetics
```

Matched controls cover all streaming masks, slabs/pencils/bricks, both
extra-degree conventions, selected and empty groups, empty spatial bins,
skew/unwrapped cells, actual source SHAKE constraints, and composition
with deformation bias. Source tensor and bin-array outputs are checked
together for ordinary profiles; composed deformation cases check the
global scalar and tensor. Independent equations use 100-digit fractions,
mass-weighted means, thermal tensors and temperature normalization, plus
occupied-bin energy identities. Twelve point/sphere/body trajectories
under four ensembles preserve every profile field exactly after restart.
