# Sphere contacts and rattler removal

`contact_numbers` counts overlapping and touching spheres.
`rattler_analysis` removes under-coordinated particles in simultaneous
waves until the remaining contact graph is stable, or an explicit
iteration limit is reached. Both calculations work without a force field
or NumPy.

```python
from matterweave import contact_numbers, rattler_analysis

counts = contact_numbers(state)
result = rattler_analysis(state, minimum_contacts=4)
print(result.flags, result.count, result.survivors)
print(result.removal_rounds, result.rounds, result.converged)
```

The [example](../examples/contact_analysis.py) analyzes a triangular core
with an attached chain, or a native JSON sphere state:

```sh
python3 examples/contact_analysis.py --out contacts.json
python3 examples/contact_analysis.py --input spheres.json --minimum-contacts 4
```

## Contacts and groups

`contact_numbers` requires State.radii and counts neighbors whose
separation is less than or equal to the sum of their radii. Exactly touching
spheres therefore count as contacts. The result is an integer tuple in
primary particle order, with zero outside `ids`. `neighbor_ids` restricts
contributors independently of the center group. Every call reads the
current radii, so changing diameters changes the geometric counts.

These are overlap contacts, independent of force magnitude or history.
They do not infer an adhesive interaction range or an ellipsoid contact
surface. A coincident pair contributes a geometric contact without needing
a direction. Finite particle masses and moments must still satisfy State's
validation rules.

## Rattler graph and removal waves

Default rattler contacts require separation strictly smaller than the sum
of sphere radii, matching source rattlers/atom radius. Thus exact touching
contributes to contact_numbers but not to the default rattler graph.

Alternatively, scalar `cutoff` selects a uniform strict distance, or
`type_cutoffs=((type_i,type_j,distance),...)` supplies symmetric pair cutoffs.
These modes work on point states too. They replace the radius rule and are
mutually exclusive. Typed rows must cover every selected type pair;
unordered duplicates are rejected. Zero cutoffs disable those edges.
No force-field coefficient inference or mixing rule is applied.

Only selected `ids` participate in the rattler graph. The initial degree
counts all selected contact neighbors, including periodic multiplicities.
At each wave, all surviving particles below minimum_contacts are removed
together. Their contributions are then subtracted from surviving neighbors
to determine the next wave. Edges between particles in the same removal
wave do not affect its membership. The implementation stores the graph
once and updates affected degrees, avoiding repeated complete neighbor
searches on long chains.

Default minimum_contacts=4; zero is allowed and removes no particles.
Default max_iterations=None reaches the stable graph. A positive limit
caps removal waves and returns converged=False if another wave is pending.
A nine-site chain with threshold two removes its ends first, then
progresses inward for five waves. A triangular core with two dangling
chain sites retains the triangle after two waves.

`RattlerAnalysis` contains:

- ids and selected_ids in primary order;
- flags, with one for a removed particle and zero otherwise;
- initial_counts before removal and remaining_counts in the returned graph;
- removal_rounds, a positive wave number for each removed particle and
  None otherwise;
- rounds, the number of removal waves performed, and converged;
- count and survivors as derived properties.

Unselected flags and counts remain zero. Remaining counts reflect the
graph after all reported removals, even when another wave is pending.
Rounds counts removal waves, rather than an additional unchanged checking
pass. Particle IDs can include zero and wide integers.

## Images, exclusions and limits

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
[snapshot analysis](structure.md). Default nearest-image contact searches
require the inclusive outer radius to be strictly smaller than half the
shortest periodic face height. Rattler distances are strict and follow the
usual half-cell rule. Complete images retain distinct physical copies and
self-image contacts. Removal applies to an owner and all its copies at
the same wave. A one-site cubic packing with radius 0.51 has six contacts
and reproduces the corresponding 27-site supercell.

Explicit native molecular topology excludes pairs with both LJ and
Coulomb factors zero. Any nonzero factor retains the whole edge. Complete
images require ImageSpecialBonds. Source inclusion can also depend on the
active force neighbor list; matched controls provide complete candidate
lists and sufficient ghost range.

Default limits are max_images=100000, max_pairs=1000000 and, for pruning,
max_terms=1000000. The work limit counts accepted candidate graph checks
and affected-owner updates. Zero-cutoff graphs still validate input
settings. Invalid groups, modes, cutoffs and iteration limits fail clearly.
Geometry uses hypot and direct norms when squared cutoff arithmetic is not
representable. Open-system unit checks span length scales 1e-200 through
1e200, with masses rescaled to keep State's finite sphere moments valid.

## Source differences and validation

Conventions were checked against the pinned
[contact manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_contact_atom.rst),
[rattler manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_rattlers_atom.rst),
[contact implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/GRANULAR/compute_contact_atom.cpp),
[OPENMP contact variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/compute_contact_atom_omp.cpp)
and [rattler implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_rattlers_atom.cpp).
Separate audits retain these source rattler differences:

- Its degree loop restricts the compute group, but its flag loop visits
  all local particles. With a positive threshold, particles outside the
  group are consequently marked as rattlers and included in the scalar
  total. Native keeps them unselected. Radius, uniform and typed modes
  reproduce the source discrepancy in the archive.
- With Newton pair off, its ghost-edge filtering removes duplicate edges
  but does not communicate the missing opposite endpoint contribution.
  In the one-site periodic fixture, its six-contact environment is treated
  as under-coordinated at threshold four. Native retains degree six and
  the stable particle. Both radius and type-style source cases are audited.
- If the last allowed wave removes the final unstable particles, source
  still warns that it failed to converge because that last wave changed.
  Native knows from the updated graph that no further removals are pending
  and reports converged=True. A five-site chain checks this case.

The [benchmark](../benchmarks/contact_analysis.py) retains raw source
decks, sphere data, contact/flag dumps and
[results](../benchmarks/results/contact-analysis/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.contact_analysis --lmp /path/to/lmp \
  --out benchmarks/results/contact-analysis
```

Matched controls cover all graph modes, thresholds, partial iteration
limits, polydispersity, independent contact groups, skew/unwrapped cells,
primitive images and exact touching. Independent random graphs rebuild
the contact network at every wave, checking flags, degrees, removal order
and convergence against the native update algorithm. Closed chains and
unit changes provide additional checks. Point, sphere and body trajectory
continuations use explicitly fixed spherical observation radii and retain
all analysis fields exactly after restart.
