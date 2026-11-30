# UF3 radial and tensor splines

`UF3` / `uf3` evaluates cubic B-spline pair potentials and three-distance
UF3 tensors. It supports single elements, alloys, explicit particle-type
mappings, local model files, and complete periodic neighbor images.

```text
E2 = sum over ordered i,j images of S_ab(rij)
E3 = sum over centers i and unordered neighbor images j,k
     of T_abc(rij,rik,rjk)
```

The ordered pair sum gives **twice** the spline energy for an isolated
unordered pair. This follows the inspected source's full neighbor list,
force updates to both atoms, and energy tally. A triplet is counted once
per center and unordered pair of distinct neighbor images. A geometric
triangle can contribute at each of its three centers.

Native pair records are `(a,b,cutoff,knots,coefficients)`. Triplet records
are `(center,j,k,cutoffs,knot_vectors,tensor)`, with all three radial axes
in **ij, ik, jk order**, including the tensor. Element names come from
`elements`. Optional `type_elements` rows `(positive_type,element)` allow
aliases and `NULL` exclusions; defaults map types 1 onward to the element
list. Every active element pair and, for `body_order:3`, every active
center/unordered-neighbor combination must be present. `body_order:2`
omits tensors. Signed finite coefficients are accepted. Identical neighbor
elements require a tensor symmetric in ij/ik and equal leg knots/cutoffs.
Heterogeneous neighbor reversal transposes the first two tensor axes.

Knots must be finite, nonnegative and nondecreasing, with four repeated
endpoints, a positive finite domain, and at least four cubic coefficients.
A pair has `len(knots)-4` coefficients. Tensor dimensions follow the three
basis counts. Cutoffs must lie inside the corresponding domains above
their lower endpoints. An active pair below its domain fails explicitly.
Triplets outside any lower domain or at/above any cutoff contribute zero,
matching the source's lower-domain triplet selection and the smooth upper
limit of its supplied fits. Entirely zero interactions bypass unused
geometry. For smooth cutoff forces, use fits with the usual zero trailing
coefficients; arbitrary native arrays are not repaired or refitted.

Forces differentiate the same tensor energy along all three distances.
Cox recursion evaluates only four active cubic bases per radial axis,
avoiding expansion into powers of the absolute distance. Pair and tensor
derivatives contribute complete cell work. The jk distance uses the
unfolded triangle between neighbor images, preserving its actual geometry.

## Files and dynamics

The [runnable example](../examples/uf3.json) loads a local
[alloy model](../examples/uf3.uf3):

```json
{"uf3":{"file":"uf3.uf3","body_order":3}}
```

The Python equivalent is `UF3.from_file(path,body_order=3)`. Source files
contain `#UF3 POT UNITS: ...` blocks and `2B`/`3B` descriptors with leading
trim zero and trailing trim three. The source additionally requires a
`uk` or `nk` spacing tag after the descriptor, although the inspected
manual omits it. Native accepts both tagged files and that manual form;
a `uk` tag is checked against the actual knot spacing. File triplet
cutoffs and knot vectors are in **jk, ik, ij order**; the reader reverses
these while retaining the coefficient tensor's ij, ik, jk axes.

`units` records file provenance. Native performs no automatic metal/real
unit conversion: masses and timestep must obey the package's consistent
units. With `body_order:2`, three-body file blocks are skipped. Model paths
resolve relative to the run file and participate in output collision
checks. Checkpoints embed all knots, coefficients, mappings and settings,
so continuing a loaded protocol does not need its original model file.

Periodic images are intrinsic; a separate image wrapper is unnecessary.
Self images retain distinct neighbor identities, shared atomic forces,
and their full cell virial. Primitive cells, skew cells, partial
periodicity and unwrapped coordinates are supported. `search` accepts
`auto`, `all` or `cell` for the unique-image fast path. `max_images`
(default 100000) bounds lattice candidates per pair and `max_sites`
(default 1000000) bounds the directed image environment; exceeding a bound
fails and requires an explicit increase. Point, sphere and body dynamics
support NVE, Nose-Hoover NVT/NPT, Langevin, and exact native continuation.
The implementation uses serial Python forces; NumPy dynamics invokes the
same force model.

## Source comparison and independent validation

The [benchmark](../benchmarks/uf3.py) and
[archive](../benchmarks/results/uf3/README.md) retain 90 matched controls,
378 source frames and 72 exact native continuations. Controls cover body
orders 2/3, uniform/nonuniform knots, single elements/alloys, asymmetric
heterogeneous tensors, NVE/NVT/NPT, interior knots, lower/upper-domain
approaches, periodic winding and one-atom primitive cells. Two additional
small-cell controls use the supplied niobium potential, with only source
metal pressure converted to native energy/volume. No energy or force
correction is applied.

Independent checks use the Bernstein polynomial limit, 80-digit de Boor
evaluation with derivative coefficient arrays, and direct directed lattice
sums. Tests also check Cartesian gradients and all nine affine cell
changes. Forty-eight native point/sphere/body ensembles include Langevin;
the four NVE refinement series have drift ratios approaching four.

Native accepts independently specified leg and bridge cutoffs, while the
inspected source requires equal legs and a bridge cutoff twice as large.
Native searches all active leg cutoffs; source triplet neighbor collection
also sits inside its two-body cutoff. Matched controls satisfy both source
restrictions. Native checks domains and tensor symmetry explicitly;
source out-of-domain indexing and asymmetric identical-element tensors
are not emulated. Source cached power-polynomial evaluation differs from
Cox recursion at floating-point roundoff, especially near spline tails.
Distributed execution and the source accelerator implementations are
outside this native implementation.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[`pair_uf3.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_uf3.rst),
[`pair_uf3.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ML-UF3/pair_uf3.cpp), and its cubic basis helpers
in `src/ML-UF3/`. The matching OPENMP and KOKKOS selection/counting paths
were inspected; numerical reference runs use the serial base style.
