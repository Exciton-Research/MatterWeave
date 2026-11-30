# Common-neighbor crystal classification

`common_neighbor_analysis(state, cutoff)` identifies FCC, HCP, BCC and
icosahedral environments from the physical cutoff-neighbor graph. It
returns patterns and the individual common-neighbor signatures used for
classification. The function works without NumPy and requires no force
field or molecule assignment.

```python
from matterweave import common_neighbor_analysis

result = common_neighbor_analysis(state, 1.6)
print(result.patterns, result.labels, result.neighbor_counts)
```

Run the [executable example](../examples/common-neighbors.py) for an FCC
crystal, or supply a native JSON input to analyze its coordinates:

```sh
python3 examples/common-neighbors.py --out common-neighbors.json
python3 examples/common-neighbors.py --input examples/nm.json \
  --cutoff 2.8 --out common-neighbors-cluster.json
```

## Geometric signatures and patterns

A neighbor is a distinct physical site strictly inside cutoff. For each
center i and neighbor j, find sites common to their two cutoff shells.
Then count bonds between those common sites, with a bond defined by the
same strict distance cutoff. A signature contains four integers:

```text
(number of common neighbors,
 number of bonds between them,
 largest degree among common neighbors,
 smallest degree among common neighbors)
```

The recognized local patterns match the source classification:

| Pattern | Label | Shell and signatures |
|---|---|---|
| 0 | unselected | Center outside the requested ID group |
| 1 | fcc | 12 neighbors, all signatures (4,2,1,1) |
| 2 | hcp | 12 neighbors, six (4,2,1,1) and six (4,2,2,0) |
| 3 | bcc | 14 neighbors, six (4,4,2,2) and eight (6,6,2,2) |
| 4 | icosahedral | 12 neighbors, all signatures (5,5,2,2) |
| 5 | unknown | Any other neighborhood |

The result `CommonNeighborAnalysis` contains primary-order `ids`, integer
`patterns`, human-readable `labels`, `neighbor_counts` and `signatures`.
Each candidate center's signature row contains `(neighbor_id,
neighbor_displacement, signature)`. The displacement points from the
center to that physical neighbor copy. Rows follow distance, owner ID
and displacement order. Noncandidate shell sizes have empty signature
rows. Unknown 12/14-site shells retain their full signatures.

`ids` restricts classified centers and must contain distinct known IDs.
Other centers have pattern zero, zero reported neighbor count and empty
signatures. All physical neighbors participate in selected centers'
graphs, including sites outside ids. Particle types do not change the
geometric graph. Interpretation as a chemical crystal classifier is
most straightforward for a single-component material.

## Cutoff, defects and periodic copies

CNA classifies topology, rather than a continuous measure of displacement.
Small distortions that preserve every relevant edge retain the same
class. A vacancy can remove the required coordination shell and produce
unknown environments. A poor cutoff can change all classifications.

Choose cutoff between the intended shell and the next shell. For
example, FCC with lattice constant a=2 uses cutoff 1.6; BCC with a=2
uses 2.42 to include its full 14-site shell. Ideal HCP with a=1 and
c=sqrt(8/3) uses 1.2. These are the archived example settings. The source
manual gives additional lattice-dependent cutoff guidance.

Nearest-image distances are the default and obey the normal half-cell
cutoff rule. `images=True` includes every physical periodic copy,
including self images, so primitive FCC, HCP and BCC cells reproduce
supercell patterns and signatures. Common-neighbor bonds use the actual
difference between two neighbor-image vectors; they do not wrap those
vectors into a different copy. Tilted and partially periodic cells use
the same geometry rules as [snapshot structure analysis](structure.md).

The analysis always uses the full geometric graph. Molecular exclusions
are not inferred from a force field or applied as weights. To match the
source, use a source neighbor list containing all geometric neighbors.
Coincident distinct sites remain well-defined graph vertices; they
normally yield unknown dense neighborhoods. No direction normalization
or inverse distance is needed.

## Limits and source conventions

`search` selects auto, all or cell. `max_images` defaults to 100000
candidate periodic translations per owner pair. `max_pairs` limits
accepted half pairs to 1000000. `max_terms` limits common-neighbor and
common-bond comparisons across the whole calculation to 1000000.
Increase the relevant bound explicitly for larger analyses. Invalid
cutoffs, groups and limits fail clearly. Ordinary extreme distance
scales use Cartesian norms when squared cutoffs underflow or overflow.

References are the [CNA manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_cna_atom.rst),
[base source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_cna_atom.cpp) and
[OPENMP source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/compute_cna_atom_omp.cpp).
The source stores at most 16 nearest and eight common neighbors and
warns when these buffers fill. Native retains complete signatures within
its stated comparison limits. Dense noncrystal shells still classify as
unknown; no truncated neighbor graph is used to infer a crystal.

The source needs a force-neighbor range plus skin greater than twice the
CNA cutoff to recover ghost neighborhoods. The benchmark uses pair_style
zero with a force cutoff twice the analysis cutoff and a positive skin.
Native constructs common neighborhoods directly from each physical
center's image star, so it requires no separate force-neighbor range.
Neither implementation needs positions beyond the geometric intersection
of the two cutoff spheres. No parent source was changed.

## Validation

The [reproducible archive](../benchmarks/results/common-neighbors/README.md)
retains 39 source controls and 78 frames with exact integer-pattern
agreement. Cases include strained FCC/HCP/BCC crystals, isolated
icosahedral environments, vacancies, selected groups, mixed particle
types, dense coincident sites, incomplete shells and primitive images.

Nine independent controls check analytic prototype classes, global
adjacency-intersection signatures, scales 1e-200 and 1e200, and primitive
versus supercell signature identity. Twelve point/sphere/asphere controls
in NVE/NVT/NPT/Langevin recompute patterns and complete signatures
identically after checkpoint continuation. Unit tests additionally check
rotation, particle permutation, coordinate wrapping, cutoff sensitivity,
unchanged classes under small displacements and resource failures.
