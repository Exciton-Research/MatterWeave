# Region-selected temperature and rescaling

`region_particle_ids` selects the current intersection of an ID group and
a supported native region. `region_kinetics` measures its translational
temperature and tensor; `rescale_region_temperature` returns a rescaling
record that changes velocities only for those selected owners.

```python
from matterweave import BlockRegion, region_kinetics, rescale_region_temperature

region = BlockRegion((0., 3., 0., 8., 0., 8.))
before = region_kinetics(state, region)
result = rescale_region_temperature(state, region, .2)
state = result.state
```

Selections are recalculated for every call. IDs default to all owners and
results follow input owner order. A side-in surface is included; a side-out
surface is excluded. All primitive, Boolean and moving native regions are
supported. Open faces preserve their underlying enclosed volume, following
MatterWeave's existing region membership convention. This differs from the
source openflag shortcut described below.

Default wrapped=True tests primary coordinates of periodic axes, preserving
already primary input bits. wrapped=False tests stored unwrapped positions.
Regions themselves are not periodically replicated. Default step uses
State.step; an explicit nonnegative integer overrides it. Moving regions
use this global step for their expressions, including after checkpoint
continuation. Motion is evaluated as a snapshot; no integration is implied.

`region_kinetics` returns [KineticAnalysis](kinetic-analysis.md), including
selected IDs, full-owner thermal rows, energy, temperature, DOF and tensor
in xx,yy,zz,xy,xz,yz order. Optional kinetic options include axes, explicit
bias, COM removal, dimension, extra_dof and boltzmann.

By default, constraints are **not inferred** from State.removed_dof. This
follows source temp/region: a constrained molecule can straddle the region
boundary, so an automatic DOF count is ambiguous. Explicit constraint_dof
can override zero. Default extra_dof=dimension retains the source code's
usual translational subtraction. Empty groups give zero energy/temperature;
zero DOF retains moments with temperature zero; negative nonempty DOF is
rejected. Two dimensions exclude z velocity; source assumes its stored
velocities already satisfy planarity.

Rescaling uses [temperature rescaling](temperature-scaling.md) with the
same current selection and DOF defaults. It preserves supplied streaming
bias, excluded components and all owners outside the selection. Positive
targets require nonzero selected thermal temperature; empty selections are
no-ops. Zero targets remove selected thermal motion. It retains cell,
positions, finite-body spin, constraint and contact history metadata.
These operations do not install a repeated spatial thermostat.

The default max_atoms=1000000 bounds the candidate ID group before spatial
filtering. Invalid regions, groups, steps, options or nonfinite results
raise ValueError. Native supports all its region types without requiring
their source accelerator counterparts.

## Source conventions and differences

Definitions were checked against pinned
[temp/region manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_region.rst),
[CPU implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_region.cpp),
[KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/compute_temp_region_kokkos.cpp)
and [region membership](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/region.cpp).
The source velocity scale command with a region compute and bias=yes
provides the direct spatial-rescaling comparison.

Two separate source audits retain known differences. The source scalar
squares velocity before applying mass, which can overflow despite finite
kinetic moments. Its differently ordered vector entries remain finite;
native factored moments preserve the scalar too. Source Region::match
also returns true for every point when openflag is set, regardless of the
enclosed volume. The KOKKOS block matcher has the same shortcut. Native
retains its enclosed volume. This is recorded as a membership convention
difference; matched volume controls exclude open-face regions.

## Reproduction and independent checks

```sh
PYTHONPATH=. python3 -m benchmarks.region_kinetics --lmp /path/to/lmp \
  --out benchmarks/results/region-kinetics
python3 examples/region_kinetics.py --target .2
```

The [benchmark](../benchmarks/region_kinetics.py) retains inputs, raw screens,
source velocities, native diagnostics and
[results](../benchmarks/results/region-kinetics/results.json). Matched
controls cover all seven primitives, Boolean volumes, moving translation
and rotation, selected/empty groups, four particle shapes, two dimensions,
unwrapped primary selection and actual source spatial rescaling.
Independent checks use direct selected kinetic sums and the final target,
including exact preservation of outside velocities. Moving-region native
ensemble continuations explicitly rebuild State.step from saved frames,
checking membership, diagnostics and rescaled snapshots after restart.
