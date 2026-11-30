# MEAM primitive cells and translated screeners

`MEAMImages` / `meam_images` supplies complete periodic image graphs for
[`MEAM`](meam.md), [`MSMEAM`](ms-meam.md) and
[`SplineMEAM`](spline-meam.md). Each image retains a separate identity in
screening and angular-density sums. Energies, owner forces and full cell
work belong to the primary cell, even when the interaction spans several
periods.

```python
from matterweave import MEAM, MEAMImages

copper = MEAMImages(MEAM.from_files("library.meam", elements=("Cu",)))
```

```json
{"style":"meam_images", "model":{
  "style":"meam_ms", "file":"library.msmeam", "elements":["Ga4"]}}
```

The [copper](../examples/meam-images.json),
[gallium](../examples/ms-meam-images.json) and
[titanium](../examples/spline-meam-images.json) examples use one-atom
primitive cells and coefficient files in the parent checkout. The
examples explicitly convert physical masses to native eV ps^2/Angstrom^2.
Coefficient-file masses remain metadata; the model does not assign them.

## Complete screening and primary densities

Conventional and multi-state MEAM enumerate all images inside the full
geometric screening radius `rc*sqrt(max_bound)`. The parent computes
`max_bound` from its Cmax screening parameters. A third atom outside the
pair/density cutoff can still screen a bond inside that cutoff, so
enumerating only radial interaction images is insufficient. The graph
includes both such translated screeners and images of the bond endpoints.
NULL/None types are omitted before enumeration.

Each temporary vertex identifies `(physical owner, lattice translation)`.
For every primary center, the graph supplies the complete set of image
neighbors within the screening radius. Screening ellipses use coherent
center-to-neighbor vectors, with each particular image excluded only from
screening its own bond. Other images of the same physical atom remain
eligible. Multi-state fits retain both primary and subtractive density
channels, and conventional fits retain their alloy, reference and 2NN laws.

Embedding energy is evaluated once per primary atom using its complete
screened density. A pair between primary vertices counts once; a pair
from a primary vertex to a translated endpoint counts one half. Halo
embedding energies are not added. Density derivatives at primary centers
retain their full weight, and all screening derivatives, including third
atom forces, enter the projected owner forces and translated cell work.

Spline MEAM instead enumerates its complete radial neighbor images. Its
angular density sums every unordered pair of distinct neighbor images
once per primary center. Species-dependent density, radial and angular
splines and the parent `U(n)-U(0)` convention are retained. Each primary
embedding has its complete derivative; radial pair energy uses the same
half-image counting. Both angular and radial image forces project onto
owners. Self-image translation forces cancel exactly and retain virial.

## Geometry, limits and execution

Open, orthogonal, restricted triclinic and independently periodic axes
are supported. Included overlaps are rejected; overlapping ignored atoms
remain inert. Unwrapped coordinates and particle permutations preserve
the same physics. Coordinates/cell entries are normalized to ordinary
floats during image construction, retaining identical arithmetic across
NumPy-generated cells and checkpoint reload.

`max_images=100000` limits candidate translations per physical pair.
`max_sites=100000` limits primary and temporary image vertices together.
Both must be positive integers; exceeding a guard requires increasing it
explicitly. This is a single-process reference graph. Open systems and
cells with every periodic face height at least twice the screening/radial
enumeration radius forward to the ordinary parent model.

Only exact `MEAM`, `MSMEAM` and `SplineMEAM` parents are accepted. Molecular
fixed-topology exclusions are not applied to the many-body density graph.
Native element aliases and NULL mappings remain available. The pinned
source spline reader requires one atom type per file element and rejects
an additional NULL type; native ignored-type behavior is a tested extension,
with the source rejection retained as a diagnostic.

The nested model loads relative library, parameter or spline file paths
using the parent format. Coefficients, mappings and graph limits are
embedded in specifications and checkpoints. Staged protocols and restart
can continue after deleting both the run file and original coefficients.
Scalar evaluation requires only the standard library. NumPy adds NVE,
NVT, NPT and Langevin dynamics, including sphere spins and oriented bodies.
All bath/particle geometries retain exact continuation.

## Source comparison and independent checks

The [benchmark](../benchmarks/meam_images.py) records 46 source controls,
322 source frames and 59 exact continuations. Cases include primitive
Cu/Ni FCC, Cu-Ni, gallium, H-Ga, BCC Ti, Ti-O, partly periodic screening,
four-repeat explicit supercells, both alloy mixing variants, dynamic
backgrounds, reference normalization, second-neighbor flags and NULL
conventional/MS types. All eight materials have NVE/NVT controls; seven
fully periodic materials also have NPT controls. Separate native controls
cover three particle geometries under four baths in all model families.

Maximum source force, energy and native pressure differences are
`7.33e-14`, `8.98e-14` and `1.07e-14`. Independent Cu/Ni/Ga cohesive
energies agree within `1.42e-10`, including the parent's interpolated
reference-pair tables. A 26-image angular identity gives energy 169
within `5.69e-14`. Integrated work for a translated screener outside the
density cutoff agrees within `2.48e-15`. NVE refinement ratios range from
`3.9999558` to `4.0000851`.
[Results, diagnostics and portable source decks](../benchmarks/results/meam-images/README.md).
Tests additionally check every Cartesian/nine affine derivative, limits,
winding, permutations, ignored overlaps, full native supercell projection,
and deleted-library/parameter/spline continuation in both JSON forms.

Consulted the [MEAM/MS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_meam.rst),
[`MEAM::getscreen`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MEAM/meam_dens_init.cpp),
[`MEAM` forces](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MEAM/meam_force.cpp),
the [spline manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_meam_spline.rst)
and [`PairMEAMSpline`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_meam_spline.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`. Source conventional
screening uses its full neighbor list and chosen skin. The native graph
uses the complete geometric radius; source controls use skin 2 to cover
all tested screening ellipses. Parent numerical/force conventions remain
as documented, including the existing MS reference-normalization fix.
No LAMMPS source is changed.
