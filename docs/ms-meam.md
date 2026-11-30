# Multi-state MEAM

`MSMEAM` (`meam_ms`) implements multi-state MEAM with primary and secondary
angular-density channels. It runs natively in the scalar and array engines,
including minimization, NVE, NVT/NPT and embedded checkpoint continuation.
The scalar model needs no external numerical library or LAMMPS installation.

```python
from matterweave import MSMEAM

material = MSMEAM.from_files(
    "library.msmeam", "HGa.msmeam", elements=("H", "Ga4"),
    type_elements=((1, "H"), (2, "Ga4")),
)
```

```json
{"style":"meam_ms", "file":"library.msmeam", "parameter_file":"HGa.msmeam",
 "elements":["H","Ga4"], "type_elements":[[1,"H"],[2,"Ga4"]]}
```

The selected element order defines parameter-file indices. Names are exact
library labels; the supplied library calls its gallium entry `Ga4`. File
paths, masses as metadata, null mappings, duplicate element selection,
parameter syntax, units and complete screening ellipses follow
[conventional MEAM](meam.md). All coefficients, including secondary-channel
parameters, are embedded in checkpoints. Both source files can be removed
after saving a run.
[`MEAMImages`](meam-images.md) extends these density and screening rules
to primitive cells with distinct translated neighbors and screeners.

## Density and file conventions

MS-MEAM libraries have 25 columns:

```text
elt lat z ielement atwt alpha b0 b1 b2 b3 b1m b2m b3m
alat esub asub t0 t1 t2 t3 t1m t2m t3m rozero ibar
```

The three added beta parameters define independent secondary radial
exponentials. Primary angular densities carry `t1`, `t2`, `t3` before
forming moment norms; secondary densities carry `t1m`, `t2m`, `t3m`.
The angular contribution is the sum of primary invariants minus the sum
of secondary invariants, divided by the square of the spherical density.
These are differences of squared moment norms, so replacing conventional
`t` values with the same MS-MEAM amplitudes does not describe the same model.
For a single cubic element with zero secondary amplitudes and augmentation
disabled, MS-MEAM reduces to conventional MEAM with the squared primary
weights. A unit test checks this reduction in energies, forces and virials.

Forces differentiate both sets of moments, all screening factors and the
embedding normalization. The local derivative calculation uses 50 moments
per atom, including the legacy reference-weight sums. The pair-table
spacing, Hermite interpolation, Rose equation, second-neighbor corrections,
ZBL blending and `ibar` functions follow the conventional implementation.
`ialloy` defaults to 1 and must remain 1: other settings produce inconsistent
primary density weights between energy and force in the reference MS-MEAM
implementation and are rejected here. `augt1` still affects the primary
`t1`; `HGa.msmeam` explicitly disables augmentation.

All 15 pair reference presets are accepted. The reference pair construction
preserves the LAMMPS MS-MEAM conventions, including primary-only angular
reference densities for `ch4`, `lin`, `zig` and `tri`, and the special `c11`
construction. Atomic embedding densities always include both channel sets
in every geometry. Fixed reference backgrounds retain the conventional
linear-weight definition used by LAMMPS. These details matter when deriving
a new parameter set; the reference presets are not interchangeable lattice
models with automatically equivalent parameters. `c11` with `nn2=1` and
binary-only element-library lattices are rejected as in conventional MEAM.

The legacy `mixture_ref_t=1` option uses raw primary weight-density sums
in MS-MEAM reference normalization, following the reference energy formula.
MatterWeave differentiates those sums. In LAMMPS 22 Jul 2025 Update 4 the
MS-MEAM force path sets the weight derivatives to zero, which can make
forces inconsistent with its energy when a noncubic reference element has
positive `ibar`. The benchmark reproduces this case with identical energies
and compares both forces against central differences of LAMMPS energies.
Native conservative forces intentionally differ in that case. The supplied
H-Ga model uses `mixture_ref_t=0` and matches reference energies and forces.

## Validation

The [benchmark](../benchmarks/msmeam_materials.py) uses the supplied
`library.msmeam` and `HGa.msmeam` files. It covers hydrogen dimers,
distorted gallium, H-Ga alloys, triclinic dynamics, NVT/NPT, all 15 pair
reference presets, nondefault angles, second-neighbor corrections and
exact restart. Independent analytic checks cover the H2 reference energy
of -4.47 eV and the Ga FCC energy of -2.897 eV/atom.
[Results, file hashes and reproduction command](../benchmarks/results/msmeam-materials/README.md).

Unit tests also check all Cartesian and six strain derivatives on a
partially screened alloy cluster, the observable effect of the secondary
channels, the zero-secondary reduction, legacy-normalization derivatives,
invalid formats and flags, null mappings, minimization and restart after
deleting both coefficient files. This is a Python reference implementation;
it does not add distributed or accelerated MS-MEAM kernels.

Both the [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_meam.rst)
and the MS branches of `src/MEAM/pair_meam.cpp`, `meam_setup_global.cpp`,
`meam_setup_done.cpp`, `meam_dens_init.cpp`, `meam_dens_final.cpp` and
`meam_force.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. The corresponding KOKKOS density
and force paths were checked for the legacy-normalization convention.
The method follows the MS-MEAM reference in that manual: Baskes,
Phys. Rev. B 75, 094113 (2007).
