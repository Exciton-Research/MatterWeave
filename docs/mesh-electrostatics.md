# Native particle-mesh electrostatics

`PPPM` computes Coulomb real-space pairs and an FFT reciprocal-space solve
inside MatterWeave. It requires the NumPy `arrays` extra, with no LAMMPS
runtime dependency. It supports fully periodic orthorhombic and restricted
triclinic cells, charges, dielectric scaling, molecular exclusions, explicit
neutralizing backgrounds, pressure tensors, NVE/NVT/isotropic NPT and
checkpoint continuation. `slab_factor` additionally supports periodic-x/y,
open-z slabs, xy tilt and selected x/y pressure control.
[Slab geometry, convergence and pressure](slab-electrostatics.md).
MPI decomposition is not yet implemented for this solver.
Permanent moments use the separate native [DipolePPPM solver](polar-mesh.md),
which includes mixed charge/dipole fields, body torques and neutral slabs.

```json
"potentials": [
  {"style": "pppm", "cutoff": 3.5, "alpha": 0.65,
   "mesh": [48, 48, 48], "order": 6, "skin": 0.3,
   "differentiation": "analytic"}
]
```

In Python, use `PPPM(...)` in `evaluate`, `velocity_verlet`, or the
`potentials=` argument of `periodic_md`. Coordinates, charges and time must
use a [consistent unit system](system-import.md#units). Do not add a separate
bare Coulomb term: PPPM already includes both real and reciprocal Coulomb.
Other pair models such as LJ can be added normally.

## Numerical controls

| Parameter | Meaning |
| --- | --- |
| `cutoff` | Positive real-space cutoff, no larger than half the shortest periodic face spacing. Default 3. |
| `alpha` | Positive Ewald splitting parameter in inverse length. Default 0.8. |
| `mesh` | Three integer grid sizes, each at least `max(4,order)`. Default `[32,32,32]`. |
| `order` | Cardinal B-spline assignment order, integer 2 through 8. Default 6. |
| `skin` | Nonnegative real-space neighbor-list margin. Default 0.3; zero rebuilds every evaluation. |
| `differentiation` | `analytic` (default) or `ik`. |
| `dielectric` | Positive divisor of energy, force and virial. Default 1. |
| `special_bonds` | Separate molecular Coulomb weights, using the same conventions as direct Ewald. |
| `neutralizing_background` | Explicitly permit net charge and include uniform-background energy and pressure. Default false. |
| `slab_factor` | Optional vacuum-extended z length divided by physical z length; greater than one, normally 3. Requires periodic x/y and open z. Default `None`. |

Wrapping PPPM with [PeriodicImages](longrange-images.md) includes every
real-space image and permits cutoffs beyond half the cell width. Reciprocal,
self and background terms remain primary-cell contributions. Wrapped real
sums bypass the pair-only neighbor cache while preserving FFT spectrum caching.

Mesh and splitting are explicit controls; they do not constitute a requested
error tolerance. Check convergence by enlarging the mesh and assignment
order, and by changing alpha/cutoff together. Increasing alpha suppresses
the real-space tail but requires more reciprocal resolution. The real sum
is truncated without shifting; particles crossing a cutoff where erfc is
still significant cause energy jumps. For tight NVE conservation the real
tail must be small relative to the desired energy error, in addition to
converging the mesh. A larger mesh alone cannot fix real-space cutoff error.

Analytic differentiation computes the exact gradient of the discretized
mesh energy. The grid introduces small position-dependent self forces and
therefore a small total-force error; refine the mesh to reduce it. The `ik`
scheme computes a reciprocal-space field and preserves total momentum to
roundoff, while its force differs from the discretized energy gradient by
mesh error. Neither method silently removes center-of-mass motion. All six
reported virials are cell derivatives of the fully periodic mesh energy,
with real-space, self/background and exclusion contributions included.
Slabs retain normal and in-plane xy cell work within their fixed-normal geometry.

## Implementation and differences from LAMMPS

Charges are spread with stable cardinal B-spline recursion. A forward FFT,
alias-corrected influence function and inverse transforms provide the mesh
potential or electric field. Analytic differentiation uses the derivatives
of the same assignment weights. The influence function uses the smoothed
PPPM form, with squared assignment aliases summed through five periodic
images on each side in each direction. It is not LAMMPS's optimized ik
influence function. Both schemes converge toward the same Ewald result.

Even-mesh Nyquist planes are omitted to preserve a Hermitian spectrum in
skewed cells. Unlike LAMMPS PPPM, native analytic differentiation supports
triclinic cells. It does not apply LAMMPS's additional approximate self-force
subtraction: retaining the force as the mesh-energy derivative makes the
analytic mode conservative. Mesh convergence tests cover both force modes.

The real-space orthorhombic kernel uses NumPy cell bins and reusable half
neighbor lists. Moving by more than half the skin or changing the cell/IDs
rebuilds them. Triclinic and slab real-space pairs currently use the scalar reference
search. Mesh stencils are processed in blocks of 512 particles to bound
temporary storage. A bounded cache holds spectra for two cell/settings
combinations. Caches are reconstructed on restart; only physical parameters
and state are stored. Changed NPT cells recompute their spectrum.

Both native Ewald solvers use standard-library erfc and full-precision
`2/sqrt(pi)`. LAMMPS's real-space implementation uses an erfc polynomial and
a rounded Gaussian-force constant; its optional pair table adds another
interpolation error. The water benchmark records raw errors and independently
calculates those reference approximations rather than changing native forces
to reproduce them.

The method and conventions were checked against the local manuals
[`kspace_style`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst),
[`kspace_modify`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_modify.rst)
and [`Developer_par_long`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/Developer_par_long.rst),
plus `src/KSPACE/pppm.cpp` (`compute_gf_ad`, `poisson_ad`, `fieldforce_ad`,
`compute_rho1d`, `compute_drho1d`), `pair_lj_cut_coul_long.cpp`, and
`src/ewald_const.h`, at revision `06428256f980b63d014d81b9ad973a6141976a1b`.

## Reproducible measurements

Run from the MatterWeave repository root:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mesh_electrostatics --lmp /path/to/lmp --out mesh-results
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.imported_water --lmp /path/to/lmp \
  --data /path/to/lammps/examples/rdf-adf/data.spce --out water-results
```

The first benchmark compares 64, 512 and 4096 jittered ions with LAMMPS direct
Ewald, including a triclinic case, a 31-frame LJ/charge trajectory, timestep
convergence and the analytic CsCl Madelung energy. It measures cold and
repeated full energy/force/virial evaluations, including real-space work.
The second imports the existing 1500-molecule water snapshot and compares
six frames with LAMMPS reading the unchanged data file in real units.
`benchmarks.rigid_water` additionally checks native PPPM/RATTLE/NVT together
on all 1500 water molecules, including exact checkpoint continuation and
4500 distance constraints. It writes a self-contained JSON run file.
[Saved results and interpretation](../benchmarks/results/mesh-and-import/README.md)

Permanent tests independently check analytic energy gradients across orders,
all six cell derivatives, odd/even meshes, neutralizing backgrounds,
exclusions beyond the real cutoff, periodic images, zero charges, neighbor
reuse, NVE timestep convergence and exact NVE/NVT/NPT restarts.

The [reciprocal-only validation](reciprocal-only.md) also isolates an actual
source analytic PPPM slab force discrepancy using zero/coul and finite
differences of the source mesh energy. Native analytic slab forces retain
the energy-gradient convention; the archived comparison distinguishes this
source force issue from background/slab pressure work.
