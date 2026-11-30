# Ackland angular crystal classification

`ackland_analysis` classifies local angular shells without a force field
or NumPy. It supports both variants of the source ackland/atom algorithm,
complete periodic images, center groups and molecular neighbor exclusions.

```python
from matterweave import ackland_analysis

result = ackland_analysis(state, 2.1)
print(result.patterns, result.labels)
print(result.histograms, result.inner_counts, result.outer_counts)
```

Codes follow this source compute: unknown=0, BCC=1, FCC=2, HCP=3 and
icosahedral=4. These differ from the codes in
[common-neighbor analysis](common-neighbors.md). Centers outside `ids`
have zero output and the label unknown. All nonexcluded neighbor types
participate regardless of membership in the center group.

The [executable example](../examples/ackland.py) analyzes a perfect FCC
crystal, or coordinates from a native JSON input:

```sh
python3 examples/ackland.py --out ackland.json
python3 examples/ackland.py --input examples/snap.json --cutoff 2.8 --legacy
```

## Shell and angular definitions

Supply a positive cutoff explicitly. It corresponds to the source force
cutoff, rather than a fitted material radius. Choose it large enough to
contain the shells of interest. The algorithm averages the squared
distances of the six nearest neighbors inside that strict cutoff, using
all available neighbors when fewer than six exist. The square root is the
returned reference distance r0. Two shells contain distances satisfying
r^2<1.45*r0^2 (n0) and r^2<1.55*r0^2 (n1).

Every distinct unordered pair of nonzero vectors in n0 contributes one
cosine to an eight-bin histogram. Its internal boundaries are -0.945,
-0.915, -0.755, -0.195, 0.195, 0.245 and 0.795. A value exactly on a
boundary belongs to the higher bin. Overlapping neighbors still enter the
radial shell when its reference distance is positive, but have no angle
and are skipped in the histogram. If all nearest distances vanish, both
shells and the histogram are empty.

For ideal environments the angular multiplicities are:

| Shell | n0 | Histogram |
| --- | --- | --- |
| FCC | 12 | (6,0,0,24,12,0,24,0) |
| BCC | 14 | (7,0,0,36,12,0,36,0) |
| HCP | 12 | (3,0,6,21,12,0,24,0) |
| Icosahedral | 12 | (6,0,0,30,0,0,30,0) |

`AcklandAnalysis` contains primary ids, patterns, labels, all-cutoff
neighbor_counts, inner_counts (n0), outer_counts (n1), reference_distances,
histograms and the chosen legacy flag. Counts and distances for unselected
centers are zero. Distances carry length units; all other observables are
dimensionless.

## Source algorithm variants

`legacy=False` follows the post-2015 source decision tree. `legacy=True`
follows its pre-2015 variant. They share shells and histograms but can
produce different classes. In particular, the updated tree identifies
any otherwise accepted chi[0]=6 shell as FCC before checking for
icosahedral order. Thus a perfect icosahedron center returns FCC in the
updated variant and icosahedral in the legacy variant. This behavior is
preserved and checked against both source modes.

The updated source also assigns unknown when all four lattice deviations
are at least 0.1, then unconditionally overwrites that assignment in its
following decision tree. Native preserves the resulting decisions. Its
OPENMP variant contains the same control flow. These classes describe
these source algorithms; use the returned histogram and an additional
structural measure when interpreting ambiguous environments.

## Images, exclusions and numerical limits

`images`, `special_bonds`, `search`, `max_images` and `max_pairs` follow
[snapshot structure analysis](structure.md). Default nearest images obey
the half-cell rule; `images=True` includes distinct physical copies and
self images. Their displacement vectors retain their image identity.
Primitive FCC, BCC and HCP environments then reproduce supercell classes
and histograms. `ids` restricts centers only.

Pairs excluded in both LJ and Coulomb channels are omitted. Any nonzero
factor retains the whole neighbor. Complete images require image-specific
topology when exclusions are supplied. Default limits are 100000 images,
1000000 accepted half pairs and 1000000 angular comparisons (`max_terms`).
The angular limit is summed across selected centers and checked before
forming each histogram. Invalid groups, parameters and limits fail clearly.

Native normalizes distances before squaring and normalizes directions
before taking their dot product. Consequently a uniform length change
from 1e-200 to 1e200 preserves classes and histograms. Source squared
distances can underflow at small units: an archived open FCC shell gives
source unknown and native FCC when scaled to 1e-200. Ordinary controls
compare at well-resolved scales. Values exactly on radial or angular
boundaries can change bins under ordinary coordinate roundoff.

## References and validation

Conventions were checked against the pinned
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_ackland_atom.rst),
[implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_ackland_atom.cpp)
and [OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/compute_ackland_atom_omp.cpp).
The [benchmark](../benchmarks/ackland.py) stores raw inputs, data, dumps,
histograms and [results](../benchmarks/results/ackland/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.ackland --lmp /path/to/lmp \
  --out benchmarks/results/ackland
```

Matched controls cover both variants, lattice prototypes, shear, vacancies,
groups, primitive images, mixed types, incomplete shells and coincident
sites. Independent checks use the exact multiplicities above and
primitive/supercell identity. Tests additionally cover exclusions,
rotations, permutations and extreme length units. Continued point, sphere
and body trajectories in NVE, NVT, NPT and Langevin compare every returned
observable after exact checkpoint restart.
