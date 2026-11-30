# Alloy mixing from separate funcfl EAM files

`EAM.from_funcfl_alloy(files, type_elements=...)` mixes named single-element
DYNAMO funcfl files into a complete native EAM table model. Each files row
is `(element,path)`. A run file uses `format: "funcfl_alloy"` and a `files`
array, with paths relative to that run file:

```json
{"style":"eam", "format":"funcfl_alloy",
 "files":[["Cu","Cu_u3.eam"],["Ni","Ni_u3.eam"]],
 "type_elements":[[1,"Cu"],[2,"Ni"],[3,"Cu"],[4,null]]}
```

Omitting the mapping assigns types 1, 2, ... in files order. Aliases and
explicit `null`/`"NULL"` exclusions use the existing EAM conventions.
Each supplied element must have an active type mapping; omit unused files.
All files participate in common-grid construction. Distinct nonempty
element names, finite tables, positive spacings/masses/cutoffs and at least
five samples on each resulting grid are required.

The [complete synthetic example](../examples/funcfl-alloy/run.json)
includes both coefficient files and a primitive-cell image sum. Its
parameters isolate numerical behavior and are not a fitted material model.

## Source mixing and grids

Common radial and density spacings are the largest respective input
spacings. Extents are the largest `(sample_count-1)*spacing` from the
active files. Counts follow the pinned source's positive `lround` rule:
`floor(extent/common_spacing+0.5)`, with samples starting at zero. Thus the
source's extra endpoint is omitted. Every input embedding, emitted-density
and effective-charge table is resampled by the same four-point Lagrange
stencil used in `PairEAM::file2array`. Its end stencil and capped interpolation
coordinate preserve source clamping for a shorter file's radial tail.

The resampled signed effective charges generate each symmetric pair table:

```text
r*phi_ij(r) = 27.2*0.529 * Z_i(r)*Z_j(r)
```

The literal conversion constants match the source. Charge signs are
retained, so cross tables can be negative. Each element keeps its own
embedding and emitted-density function, and the largest input cutoff
becomes the global alloy cutoff. No cross-element parameter fit is inferred.

The resulting model uses the existing native five-point-slope Hermite
interpolation, analytic embedding forces and cell work. Native endpoint
slopes and linear extrapolation retain their
[existing numerical conventions](native-coverage.md). In particular,
runtime evaluation beyond the final radial sample retains the existing
native extrapolation difference from source endpoint clamping; the matched
trajectory controls stay within the common interpolation range. The
short-input-file resampling clamp is separately tested and matched.
The existing single-file `from_funcfl` reader retains its original grid.

Use `PeriodicImages` around the EAM specification for
[complete image environments](metal-images.md). Ordinary and image models
support minimization, point/sphere/body dynamics, thermal/pressure controls,
protocols and exact restart. File units remain unchanged. Reference masses
are exposed as `model.masses`; supplied State masses remain explicit.

Run-file dependency protection includes every funcfl file in list and
dictionary potential syntax, including nested image wrappers. Once read,
the native specification and checkpoints contain expanded alloy tables,
mapping and image settings. Continuation requires no original funcfl files.

## Independent and source validation

Independent synthetic files use `F_i(rho)=k_i*rho^2`,
`f_i(r)=beta_i*(4-r)^2` and `Z_i(r)=a_i*r`, including a negative charge
profile and distinct grids. Away from the endpoint stencils a heteronuclear
dimer has
`E=(k_X*beta_Y^2+k_Y*beta_X^2)*(4-r)^4+27.2*0.529*a_X*a_Y*r`.
Four interior-distance energy, force and virial controls agree within
`2.23e-15`. Unit tests also check polynomial resampling, resulting counts,
short-file tail clamping, aliases, exclusions, dependency tracking, all
finite-particle ensembles and a protocol resumed after deleting both files.

The [reproducible benchmark](../benchmarks/results/funcfl-alloy/README.md)
retains 27 source controls and 243 matched frames: synthetic binary/ternary
alloys, unchanged Cu/Ni/Ag files in three combinations, triclinic/slab/wire
geometry, aliases, excluded overlaps, NVE/NVT/NPT, a dimer and a short-grid
clamp. Maximum source differences are `7.11e-15` in energy, `8.00e-15` in
force and `1.82e-16` in pressure. Timestep refinement gives energy-drift
factors `4.000003..4.000009`; all 39 archived continuations are exact.
Published potential hashes and all source inputs are retained.

LAMMPS hybrid controls assign zero interactions only to excluded pairs,
leaving active EAM diagonal pairs available for source off-diagonal mixing.
An all-pair zero overlay would alter that source mixing selection.

References checked at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[EAM manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_eam.rst),
[funcfl reading, common grids and mixing](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MANYBODY/pair_eam.cpp),
and [hybrid mixing selection](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_hybrid.cpp).
