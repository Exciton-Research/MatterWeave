# Independent momentum correction of chunks

`chunk_momentum_correction` removes selected center-of-mass velocity
components and orbital rotation independently for each chunk. Optional
rescaling restores each chunk's original translational kinetic energy
when its remaining energy is positive. It returns the corrected immutable
State and per-chunk diagnostics. `remove_chunk_momentum` returns only State.

```python
from matterweave import chunk_momentum_correction, remove_chunk_momentum

labels = (1, 1, 2, 2)
result = chunk_momentum_correction(state, labels, angular=True, rescale=True)
print(result.chunks[0].removed_center_velocity)
corrected = remove_chunk_momentum(state, labels, linear=(1, 0, 1))
```

Labels and groups follow [chunk kinetic analysis](chunk-kinetics.md).
Label zero and owners outside selected `ids` retain their velocities.
Explicit `chunks` controls order and can retain empty rows; every positive
assignment must have a defined chunk. `linear` defaults to (1,1,1),
`angular` and `rescale` to False. All-zero linear flags with angular=False
provide a valid observation without modifying State. Empty selections
likewise return the original State.

Each chunk is corrected from the original snapshot. Linear removal
subtracts only enabled components of its mass-center velocity. Angular
removal subtracts omega cross (r-C), using unwrapped positions and an
orbital inertia fit. Spheres' own angular velocities and bodies' world
angular momenta are preserved. Intrinsic inertia/spin do not enter this
orbital projection. Positions, geometry, charges, types, constraints,
cell, time metadata and all other nonvelocity State fields are unchanged.

Rescaling acts on all three remaining velocity components. A chunk whose
residual energy is zero stays at zero, with factor one; no thermal field is
invented. Other chunks restore their energy independently, even if the
first output row is empty. A fully removed rigid velocity field therefore
cannot conserve its former kinetic energy by scalar multiplication alone.

`ChunkMomentumEntry` records label, selected IDs, removed center/angular
velocities, rescale factor and energies before/after. The enclosing
`ChunkMomentumCorrection` retains State, all selected contributing IDs,
assignments and the ordered entries. Empty entries have zero velocities
and energies and factor one. Corrections partition owners once, with
work proportional to owners plus chunks. This is a snapshot operation;
it does not install a recurring integration fix or thermostat.

## Numerical conventions and source comparisons

Definitions follow the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_momentum.rst)
and [chunk implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-FIX/fix_momentum_chunk.cpp).
Projection and finite-range conventions follow
[group momentum correction](momentum.md). In particular, angular modes
use a relative inertia eigenvalue threshold, default eigen_tolerance=1e-12,
and the energy ratio's square root is formed with binary exponents.
Default max_atoms=1000000 and max_chunks=1000000 bound selections/rows.
Invalid settings and nonrepresentable requested results raise ValueError.

The pinned chunk fix tests ke_chunk_new[0] for every chunk's rescale factor.
This suppresses restoration in later chunks when the first is empty, and
can divide a zero-residual later chunk by zero when the first has energy.
Native tests each chunk's own residual energy. These differences are
reproduced in separate source audits. The base momentum fix and its KOKKOS
variant have a single group energy and do not contain this chunk-index
condition; no accelerated chunk variant exists in the pinned tree.

Source omega/chunk also uses a dimensional determinant threshold; selected
near-line angular modes can change when length units change. Native uses
relative eigenvalues. Source rescaling can overflow its energy ratio before
taking a finite square root. Separate audits preserve both behaviors.

```sh
PYTHONPATH=. python3 -m benchmarks.chunk_momentum --lmp /path/to/lmp \
  --out benchmarks/results/chunk-momentum
python3 examples/chunk_momentum.py --angular --rescale
```

The [benchmark](../benchmarks/chunk_momentum.py) retains raw decks, data,
screens, velocity/spin dumps and
[results](../benchmarks/results/chunk-momentum/results.json). Controls
compare before/after owner velocities, finite spin preservation, selected
axes, groups, label zero, empty chunks, two dimensions and tilted/unwrapped
cells. They perform one correction without integrating positions. Independent
100-digit inverses and projections check all eight linear masks and both
angular/rescale choices for two full-rank chunks. Twelve native ensemble
continuations reproduce the same snapshot correction and diagnostics after
restart; they do not claim that these observations schedule corrections
inside the trajectory integrator.

[Scheduled group corrections](momentum-control.md) can act independently on
explicit disjoint ID groups or complementary current volumes. Their source
controls include static and dynamic two-bin momentum/chunk partitions.
