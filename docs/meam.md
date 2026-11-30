# Conventional MEAM

`MEAM` (`meam`) implements conventional Baskes modified embedded-atom
interactions inside MatterWeave. It includes screened angular densities,
alloy mixing, first- and second-neighbor reference pair functions, short-range
ZBL blending, analytic Cartesian forces and six configurational virials.
The scalar engine uses only the Python standard library. NumPy adds array
trajectories, thermostat/barostat chains and checkpoint continuation.

## Supply a material model

```python
from matterweave import MEAM

copper = MEAM.from_files("library.meam", "Cu.meam", elements=("Cu",))
silicon_carbide = MEAM.from_files(
    "library.meam", "SiC.meam", elements=("Si", "C"),
    type_elements=((1, "Si"), (2, "C")),
)
```

Equivalent entries in a JSON run file are:

```json
{"style":"meam", "file":"library.meam", "parameter_file":"SiC.meam",
 "elements":["Si","C"], "type_elements":[[1,"Si"],[2,"C"]]}
```

Paths are relative to the run file. `parameter_file` may be omitted or null
for library defaults. `elements` selects library entries and defines the
one-based indices used by the parameter file; its order matters. The first
matching library entry wins when a library repeats an element name.
`type_elements` defaults to types 1, 2, ... in selected element order.
Multiple types may map to one element; null or `"NULL"` excludes a type
from this interaction, including screening and density contributions.

Libraries use the conventional 19 columns, with quoted or unquoted names:

```text
elt lat z ielement atwt alpha b0 b1 b2 b3 alat esub asub
 t0 t1 t2 t3 rozero ibar
```

Entries may span lines. Parameter files accept comments, quoted lattice
names, multiline indices and Fortran D exponents. `t0` must equal 1;
`z` must match the reference lattice coordination. Atomic numbers and masses
must be positive. The exposed `elements` and `masses` are metadata; supply
particle masses separately. For LAMMPS metal-unit files the interaction
returns eV and eV/Angstrom; consistent native dynamics requires masses in
eV ps^2/Angstrom^2 and time in ps. The benchmark records the conversion used.

Direct construction accepts `MEAM(library, parameters, type_elements=())`,
where each parameter is `(keyword, indices, value)`, for example
`("Cmin", (1, 1, 1), 0.8)`. Indices start at 1. Run files and checkpoints
embed these library entries and ordered parameter records, so restarting
requires neither original potential file. Repeated assignments use the last
value. Upper-triangular element-pair conventions match LAMMPS; use indices
with the first element no greater than the second for pair coefficients
and the first two screening indices. `nn2`, `zbl` and `theta` assignments
are normalized to that order.

## Equations and numerical conventions

The energy is a sum of screened pair terms `S_ij * phi_ij(r)` and one
embedding term per included atom. The embedding is
`A * Ec * rhobar * log(rhobar)` for positive normalized density. At
nonpositive density it is zero, or `-A * Ec * rhobar` with `emb_lin_neg=1`.
Neighbor radial densities are element-dependent exponentials. Their vector,
symmetric rank-two and rank-three moments form the three angular density
invariants. All three `ialloy` rules, composition-dependent reference
normalization and dynamic background normalization are supported.

`S_ij` multiplies the radial cutoff by the screening factors from third
atoms in the bond's screening ellipse. Both use
`fc(x) = [1 - (1-x)^4]^2` on `0 < x < 1`, with constant continuations
outside that interval. Forces differentiate radial density, angular moments,
alloy weights, density normalization and every screening factor. A small
local scalar differentiation calculation takes the embedding derivatives
with respect to 30 density moments per atom; neighbor geometry and screening
then use explicit chain-rule derivatives. Forces do not use numerical
energy differences. Pair and screening displacements supply the global
virial, including periodic cells.

Reference pair functions use the Rose equation of state and the embedding
energies of the selected reference structures. Second-neighbor corrections
use the conventional series of at most ten terms and binary-lattice
corrections. The pair function is sampled at 1000 points with
`dr = 1.1 * rc / 1000`, then evaluated with cubic Hermite interpolation.
Nodal slopes use the conventional five-point interior formula, one-sided
first slope and zero last slope. ZBL uses the conventional MEAM constants
and the smooth transition at reduced Rose distances -3 through -1.

Supported pair reference structures are `fcc`, `bcc`, `hcp`, `dia`, `dia3`,
`dim`, `b1`, `b2`, `c11`, `l12`, `ch4`, `lin`, `zig`, `tri` and `sc`.
Binary-only `b1`, `b2`, `c11` and `l12` are rejected as element library
reference lattices. `c11` does not define a second-neighbor correction and
is rejected with `nn2=1`. `theta` controls zigzag/trimer reference geometry.
The supported `ibar` choices are -5, 0, 1, 3 and 4, including the smoothed
negative-gamma continuation for 0/4. `ibar=2` is unimplemented in the
conventional reference and is rejected here as well. A singular derivative
at `gamma=-1` for signed-square-root density raises a readable error.

All conventional parameter keywords are accepted: `rc`, `delr`, `Ec`,
`alpha`, `rho0`, `delta`, `lattce`, `attrac`, `repuls`, `nn2`, `Cmin`,
`Cmax`, `augt1`, `gsmooth_factor`, `re`, `ialloy`, `mixture_ref_t`,
`erose_form`, `zbl`, `emb_lin_neg`, `bkgd_dyn` and `theta`. Defaults follow
the conventional model, including augmentation `t1 += 3*t3/5` unless
`augt1=0`. Invalid flags, incomplete mappings, overlapping included atoms
and nonfinite coefficients are rejected.

## Geometry and scope

Both open boundaries and orthorhombic/restricted-triclinic periodic cells
are supported. The native neighbor search includes the complete screening
ellipse, even when a third atom lies beyond the pair force cutoff. Its
radius is `rc * sqrt(bound)`, where `bound` is at least the conventional
default `2.8^2 / (4*(2.8-1))` and includes each larger geometric bound
`Cmax^2 / (4*(Cmax-1))` for `Cmax > 2`. For `Cmax <= 2` the exact geometric
bound is 1, avoiding a spurious singularity at `Cmax=1` found in a supplied
seven-element alloy file. Screening requires `Cmax > Cmin` and `Cmax > 0`.

This screening radius must fit within half every periodic face spacing.
Replicate smaller periodic systems before running them. As with the other
native many-body models, multiple images of the same atom are not summed.
[`MEAMImages`](meam-images.md) supplies complete image screening and density
graphs for smaller primitive cells, including translated third atoms.
LAMMPS screens with its full neighbor list, including its chosen skin.
Extreme screening parameters or insufficient skin can therefore give a
different third-atom set there; MatterWeave uses the geometric radius
independently of a neighbor-list rebuild schedule.

The model works with minimization, scalar/array NVE, NVT and all four native
NPT modes. This implementation covers conventional MEAM. [MS-MEAM](ms-meam.md)
has extra density channels and a different library format, implemented by
the separate `MSMEAM` class and `meam_ms` run-file style.
It is also distinct from [spline MEAM](spline-meam.md). Distributed MEAM
and accelerator kernels remain outside this implementation.

## Validation and references

The [reproducible benchmark](../benchmarks/meam_materials.py) compares real
Cu, Ni, SiC, five-element and seven-element second-neighbor alloy files
against LAMMPS, plus all 15 reference structures and optional conventions.
It checks forces, energies, six pressure components, triclinic trajectories,
NVT, four NPT modes and exact restart. An independent FCC copper check gives
its analytic -3.54 eV/atom cohesive energy. Unit tests cover an independently
calculated dimer energy, partially screened bonds, a screener outside the
force cutoff, force/strain derivatives, density branches, invalid files,
minimization and restart after removing both coefficient files.
[Recorded results and reproduction command](../benchmarks/results/meam-materials/README.md).

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_meam.rst)
and implementation were consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`: `src/MEAM/pair_meam.cpp`,
`meam_setup_global.cpp`, `meam_setup_param.cpp`, `meam_setup_done.cpp`,
`meam_funcs.cpp`, `meam_dens_init.cpp`, `meam_dens_final.cpp` and
`meam_force.cpp`. Runtime comparisons use LAMMPS 22 Jul 2025 Update 4.
The formulas follow Baskes, Phys. Rev. B 46, 2727 (1992), and the reference
pair construction described in the cited manual/source. LAMMPS is used only
as an external development reference.
