# Native spline MEAM

`SplineMEAM` (`meam_spline`) implements the Lenosky spline-based MEAM
family, including its multicomponent variant. It uses native analytic
forces, not a LAMMPS runtime. This is a distinct family from conventional
library/parameter-file [MEAM](meam.md) and [multi-state MEAM](ms-meam.md),
which have separate native implementations.

```text
E = sum_(i<j) phi_type_i,type_j(r_ij) + sum_i [U_type_i(n_i)-U_type_i(0)]
n_i = sum_j rho_type_j(r_ij)
      + sum_(j<k) f_type_j(r_ij)*f_type_k(r_ik)*g_type_j,type_k(cos(theta_jik))
```

Embedding belongs to the center species; emitted density and radial
angular weights belong to the neighbor species. The angular function
depends symmetrically on the two neighbor species. Forces differentiate
all radial and angular contributions. All six global virials are included.
The per-species `U(0)` subtraction gives an isolated atom zero energy,
matching LAMMPS's defined normalization without a fitted energy offset.

## Input

Single-species historical files require an element label:

```json
{"style":"meam_spline", "file":"Ti.meam.spline", "element":"Ti"}
```

Multicomponent files contain their element names:

```json
{"style":"meam_spline", "file":"TiO.meam.spline",
 "type_elements":[[1,"Ti"],[2,"O"]]}
```

Python uses `SplineMEAM.from_file(path, element=..., type_elements=...)`.
Paths in JSON are relative to the run file. Default mappings follow file
element order. Native mappings can repeat an element or explicitly map a
particle type to `null`/`"NULL"` to exclude it. Unlike the LAMMPS
implementation, the native model does not require one atom type per
element. Unmapped particle types raise an error.

An inline model takes `elements`, `pair`, `density`, `embedding`, `radial`
and `angular`, plus optional `type_elements`. Every spline specification
is `[x_knots,y_knots,left_slope,right_slope]`. There is one density,
embedding and radial function per element. Pair and angular arrays use
upper-triangular order `(0,0),(0,1),...,(1,1),(1,2),...`, with all
symmetric species combinations supplied.

Both historical and `meam/spline N elements...` file formats are read.
The latter requires `spline3eq` before each function. Functions appear as
all pair, all density, all embedding, all radial and all angular splines.
Each has a knot count, two endpoint slopes and three-column knot rows.
Historical files also have a descriptive flags line. Supplied curvature
columns are ignored and recomputed from the endpoint slopes, as in LAMMPS.
Truncated files, unsupported function markers, nonfinite data, unordered
knots, missing functions and trailing data are rejected.

## Numerical conventions and execution

Functions are clamped cubic splines on their actual increasing knots,
with linear endpoint extrapolation and consistent first derivatives.
Nonuniform knots need no compilation option. This corresponds to the
general spline formulation; LAMMPS also provides an optimized uniform-grid
implementation selected at build time. No artificial knot resampling is
performed. At least two knots are required.

The global cutoff is the largest endpoint among pair, density and radial
functions. All three use that global neighbor range, including endpoint
extrapolation when a function's own grid ends earlier. Angular and
embedding domains do not determine the neighbor cutoff. No energy shift,
taper or tail is added; parameter files must supply suitable behavior.
Pairs strictly inside the cutoff contribute. Active overlaps are errors.

File units are preserved, normally eV and Angstrom. Spline files contain
no masses; supply consistent particle masses, velocities and timestep.
Open, orthorhombic, restricted triclinic and partly periodic cells work.
Periodic cutoffs cannot exceed half the shortest periodic face height.
[`MEAMImages`](meam-images.md) retains all radial images and distinct
angular-density neighbors for smaller primitive cells.
As with other many-body models, pair exclusions are not applied.

The native model composes with other registered force terms and supports
minimization, scalar dynamics, NumPy integration, protocols and exact
checkpoint continuation. Checkpoints embed all curves and mappings, so
the original file is unnecessary on restart. The scalar force engine uses
the standard library. MPI and accelerator implementations are not included.

## Validation and references

[Benchmark](../benchmarks/spline_materials.py) and
[measurements](../benchmarks/results/spline-materials/README.md) compare
real `Ti.meam.spline` and dilute `TiO.meam.spline` files with LAMMPS on
128-atom trajectories and a triclinic snapshot. Energy gradients are also
checked independently on the real imported functions.

A closed-form right-triangle test uses `rho=phi=0`, `f=1`, `g(c)=c` and
`U(n)=n^2`. Its energy is 1, with forces `(-1,-1,0)`, `(0,1,0)`,
`(1,0,0)` at `(0,0,0)`, `(1,0,0)`, `(0,1,0)`. Tests also exercise
mixed-species derivatives of all five function families, six cell
derivatives, a nonuniform exact cubic, extrapolation, symmetric indexing,
exclusions, energy normalization, minimization and file-independent restart.

The [LAMMPS manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_meam_spline.rst)
and `src/MANYBODY/pair_meam_spline.cpp` / `.h` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
