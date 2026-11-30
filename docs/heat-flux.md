# Heat current from particle energies and stresses

`heat_flux` contracts per-particle energies and stresses with current
primary-particle velocities. It returns total, convective and conductive
current, with optional division by a specified volume. Both symmetric
six-component stress and nonsymmetric nine-component centroid stress
are supported.

```python
from matterweave import heat_flux

current = heat_flux(state, potential_energies, stress)
flux = heat_flux(state, potential_energies, stress, volume='cell')
print(current.total, current.convective, current.conductive)
print(current.vector)  # source order: total xyz, convective xyz
```

For each selected owner i,

    convective = sum((KE_i+PE_i)*velocity_i)
    conductive = -stress_scale * sum(stress_i @ velocity_i)
    total = convective + conductive

Default results have energy*velocity units and are extensive, matching
source compute heat/flux. A volume divides all three vectors to produce
energy/area/time. The reported six-vector contains total followed by
convective current; conductive is available separately.

Supply particle potential energies and stress for an interacting system.
This function does not derive a per-particle decomposition from global
forces, energy or virial. Missing potential_energies and stress are zero,
so omitting both gives the ideal translational convective current. Missing
kinetic_energies uses KE_i=mass_i*|velocity_i|**2/2 in consistent native
units. Explicit kinetic_energies overrides that calculation and must be
nonnegative. Potential energies are signed. Intrinsic particle rotation
is not included by the default translational kinetic energy.

All supplied arrays use full State storage order, including owners outside
the selected group. Values must be finite, and count mismatches raise
ValueError. ids selects distinct known persistent IDs; all owners are
selected by default. Empty selections return zero vectors. The default
max_atoms=1000000 bounds selected IDs, with bounded iteration for group,
field and tensor-row inputs. Current laboratory velocities are used;
no streaming or center-of-mass bias is implicitly removed.

## Tensor convention and units

Six-component rows are

    xx, yy, zz, xy, xz, yz

Nine-component rows append

    yx, zx, zy

For nine components, the matrix rows are (xx,xy,xz), (yx,yy,yz) and
(zx,zy,zz). The contraction uses this matrix directly, preserving its
orientation. Mixed row widths are rejected. Stress has the source sign:
negative kinetic/virial stress times volume. To use the usual virial-only
heat-current definition, supply virial-only stress. Including a kinetic
stress contribution instead computes exactly that alternative contraction.

stress_scale is a positive conversion factor from supplied stress*volume
units into energy units. Its default is 1 for consistent native data.
For source output in a different unit system, use 1/nktv2p and provide
kinetic energies already expressed in the same energy units as potential
energy. The benchmark includes metal-unit conversion using the pinned
source's constants; the routine does not infer a unit system from arrays.

The selection's energy and stress fields must include the desired
interaction contributions with every relevant neighbor. A symmetric
partition and a centroid partition can produce different currents for
angular and other many-body interactions. The function retains the
chosen input decomposition; it does not convert between definitions.

## Normalization, metadata and continuation

volume=None returns extensive currents. A positive scalar divides by
that volume. volume='cell' divides by the current cell's three length
factors, including in tilted cells. This always means the entire cell
volume, even when ids selects a subset; an appropriate smaller observation
volume can instead be supplied explicitly. No cell is needed without
cell normalization.

HeatFlux retains ids, total, convective, conductive, normalization and
stress_components. normalization is empty for extensive current, a
one-element tuple for explicit volume, or the three cell lengths for
cell volume. Keeping factors avoids multiplying a cell volume that may
exceed the finite range before division. Owner order and finite-particle
shape/spin do not affect the contraction when input arrays are reordered
consistently. Observations reconstructed from checkpoint-restored snapshots
and the same field definitions continue exactly.

The [Python example](../examples/heat_flux.py) accepts an optional native
JSON State input and a JSON object of heat_flux field/options arguments.
Without a fields file it reports the ideal convective current:

```sh
PYTHONPATH=. python3 examples/heat_flux.py --input examples/group_spring.json
PYTHONPATH=. python3 examples/heat_flux.py --input run.json --fields particle-fields.json
```

## Source references and numerical conventions

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [heat/flux manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_heat_flux.rst)
- [implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_heat_flux.cpp)
- [stress and centroid definitions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_stress_atom.rst)
- [centroid stress implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_centroid_stress_atom.cpp)
- [particle kinetic energy](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_ke_atom.cpp)
- [unit conversion constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/update.cpp)

The source receives its particle fields from separate computes and sums
(KE+PE)*v and stress*v before applying its stress conversion. Native
accepts explicit fields and performs dimensional products/normalization
without prematurely adding energies or forming large products. A rare
exact-rational fallback preserves finite signed cancellation and collective
subnormal contributions. This also permits normalization when unscaled
intermediate current or cell volume cannot fit. Final unrepresentable
returned current components raise ValueError. Total and its two portions
are summed separately, so adding the two rounded portions can differ
from total in the last bits.

This is the explicit-field heat/flux contraction. Pair-callback TALLY
styles and thermal-conductivity correlation/integration are separate
operations. The [validation archive](../benchmarks/results/heat-flux/README.md)
retains matched source currents and per-particle fields, independent
native decompositions for ideal gas/LJ/bond/angle systems, symmetric and
centroid tensors, explicit stress-unit conversion, separate numerical
range audits, 100-digit contractions, closed current formulas and twelve
exact ensemble continuations.
