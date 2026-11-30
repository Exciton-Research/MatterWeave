# Periodic neural-network environments

`PeriodicImages` (`periodic_images`) accepts `NeuralNetworkPotential`,
including native JSON models and imported short-range n2p2 models. It sums
complete image environments in primitive cells whose cutoff exceeds half
a periodic face height. No external neural runtime is needed for evaluation.

```json
"potentials": [{"style": "periodic_images", "pair": {
  "style": "neural_network", "format": "n2p2", "file": "model-directory",
  "type_elements": [[1,"H"], [2,"O"], [3,"H"], [4,null]],
  "cflength": 0.8, "cfenergy": 1.6
}}]
```

The [inline example](../examples/neural-images.json) is a one-particle
synthetic network with a closed-form energy and cell work. It requires
no external files and is a numerical demonstration, not a fitted material.

## Counting and diagnostics

Every image entry is a separate neighbor in the central particle's
descriptor sum. Unordered pairs of those entries form angular terms even
when they belong to different images of the same physical atom. A narrow
angular descriptor's third side is the difference of the two image
vectors in that central environment, rather than another nearest-image
distance. Atomic networks, normalization and offsets are evaluated once
per primary particle. Forces fold all image derivatives onto physical
owners. Self-image edges have exactly zero translation force but retain
their complete cell work, including all shear components.

All [native and imported descriptor conventions](neural-networks.md)
remain unchanged: six resolved-species and five atomic-number-weighted
n2p2 families, nine global cutoffs, compact subtypes, activation functions,
scaling and explicit units. In particular, compact angular descriptors
retain n2p2 v2.2.0's omission of exact collinear triplets. A new image sum
does not remove that source model's endpoint discontinuity.

Excluded types contribute neither descriptors nor atomic energy. Aliases
retain the same physical species. Excluded overlaps are permitted; active
overlaps and missing types are errors. Molecular exclusions and weighted
environment graphs are rejected.

For a wrapped neural model `p`, `p.symmetry_values(state)` returns raw
descriptor rows and `p.atomic_energies(state)` returns atomic energies,
both in primary-particle order with the same image sum as evaluation.
Excluded rows are zero. The unwrapped model's diagnostic methods retain
their ordinary nearest-image behavior.

The [periodic geometry, limits and cost rules](periodic-images.md) apply.
Angular descriptor work grows quadratically with the number of neighbors
in each environment; small dense cells and large cutoffs can be expensive.
The implementation uses the existing analytic derivative graph and Python
standard library. It provides minimization, point/sphere/body integration,
thermal/pressure controls, protocols and exact restart. Checkpoints embed
expanded models and mappings; original n2p2 or JSON files are unnecessary
after restart.

## Independent and source validation

A one-particle cubic cell with side `r=1.2` and cutoff `1.6` has six axial
neighbors. Let `f=(1+cos(pi*r/1.6))/2` and
`g=exp(-0.2*(r-0.1)^2)*f`. The radial descriptor is `6*g`.
A wide angular descriptor with `eta=0`, `lambda=1`, `zeta=2` is `6*f^2`:
three opposite pairs vanish and twelve perpendicular pairs contribute.
The example's linear network gives `E=1.8*g+1.2*f^2+0.07` and each diagonal
cell work is `-r*dE/dr/3`. Energy `0.3026797990013581` and diagonal work
`0.5264090704435268` agree within `4.45e-16`, with exactly zero force.

The [reproducible benchmark](../benchmarks/results/neural-images/README.md)
contains 41 unchanged-source HDNNP controls and 205 frames. They cover all
eleven descriptor families, nine cutoff types and compact subtypes,
triclinic/slab/wire cells, aliases, excluded overlaps, nontrivial scaling,
explicit units, NVE/NVT/NPT, and unchanged H2O RPBE-D3 and Cu2S PBE models.
Maximum differences are `7.55e-14` in energy, `3.51e-13` in force and
`5.95e-15` in pressure. Five replicated 108-particle controls agree within
`2.07e-15`. Three energy refinements give factors `3.999980..4.000079`.
All 77 archived continuations are exact; 19 captured pre-change controls
retain identical nearest-image energies, forces and cell work. Unit tests
also check Cartesian and nine affine derivatives, 45 finite-particle
ensemble continuations and a protocol resumed after deleting its models.

The models above assess numerical agreement, not predictive accuracy or
transferability of the primitive test geometries. Imported files are
unchanged and hashed in the benchmark record.

References checked at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[HDNNP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_hdnnp.rst),
[neighbor transfer and source interface](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ML-HDNNP/pair_hdnnp.cpp),
and n2p2 v2.2.0 `SymFncExpRad`, `SymFncExpAngn`, `SymFncExpAngw`,
`SymFncCompRad`, `SymFncCompAngn`, `SymFncCompAngw` and their weighted
implementations. The pinned n2p2 source archive has SHA256
`4acaa255632a7b9811d7530fd52ac7dd0bb3a8e3a3cf8512beadd29b62c1bfef`.
The source sends every ghost-image neighbor entry to n2p2, whose angular
loops pair distinct entries independently of their shared physical tag.
