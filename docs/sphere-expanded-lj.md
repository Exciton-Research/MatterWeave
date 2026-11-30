# Expanded LJ from current sphere radii

`SphereExpandedLennardJones` / `sphere_expanded_lj` and
`SphereExpandedLennardJonesMixture` / `sphere_expanded_lj_mixture`
use the current spherical particle radii to choose each pair's radial
shift. They implement source `lj/expand/sphere`, including polydisperse
particles, typed coefficients, source mixing, full cell work, image sums
and exact continuation. The [complete example](../examples/sphere-expanded-lj.json)
contains independently sized particles and an explicit cross assignment.

```python
from matterweave import SphereExpandedLennardJones

pair = SphereExpandedLennardJones(epsilon=.4, sigma=.4,
                                 core_cutoff=1.8,
                                 cutoff_mode="energy_shift")
```

## Actual particle sizes and cutoff geometry

For particles `i,j`, define `delta=radius[i]+radius[j]` and `h=r-delta`.
The unshifted energy and radial force are

```text
E(r) = 4*epsilon*((sigma/h)^12-(sigma/h)^6)
F(r) = 24*epsilon/h*(2*(sigma/h)^12-(sigma/h)^6)
```

The physical center cutoff is `core_cutoff+delta`. Unlike the
[fixed-shift model](expanded-lj.md), this delta is read anew from actual
`State.radii` for every evaluation. It is not inferred from type or from
ellipsoid axes. Sphere radii must be finite and positive; point and
ellipsoid states without spherical radii are rejected. Active cores
require `r > radius[i]+radius[j]`. Zero epsilon disables a pair even when
its centers are inside that boundary.

The current neighbor bound uses each present type's largest radius and
each active pair's core cutoff, and is recomputed after radius changes.
`interaction_cutoff(state)` reports this bound. The stored `cutoff`
attribute gives the largest **core** cutoff; it does not include particle
sizes. Zero-epsilon rows do not increase the active search bound. Center
forces and affine cell work hold the instantaneous radii fixed, with
virial formed from center separation times force.

`cutoff_mode` accepts `none` (default), `energy_shift` and `force_shift`.
The energy shift subtracts ordinary LJ at `core_cutoff`; force shifting
also subtracts its radial force and adds the corresponding linear energy
term. Both energies then vanish at the actual center cutoff. `search`
accepts `auto`, `all` or `cell`. No tail correction is added.

## Source offset and mixing conventions

Source `lj/expand/sphere` shifts energy by ordinary LJ evaluated at
`core_cutoff+radius[i]+radius[j]`, although its gap at that cutoff is
`core_cutoff`. Its shifted energy therefore generally retains an endpoint
residual. The native offset makes the energy reach zero while retaining
the source pair forces. The benchmark preserves raw source energies and
the independently calculated active-pair corrections. Its crossing case
has correction `.0001483913404529298` before exiting cutoff and zero
afterward. Source OpenMP and KOKKOS kernels contain the same radius-based
offset expression.

Mixture rows are `[type1,type2,epsilon,sigma,core_cutoff]`. Every declared
type requires a diagonal row. Geometric/arithmetic mixing uses the
geometric energy mean and the selected distance means for sigma and core
cutoff. Explicit cross rows override mixing.

The pinned sphere source also accepts `sixthpower`, but passes zero
widths to its energy-mixing function. Thus an unspecified unlike pair
gets **zero epsilon**. Native sphere mixing preserves this behavior,
with sixth-power sigma/core-cutoff means. Use an explicit cross row to
assign a nonzero interaction. This convention differs from the
ordinary fixed-shift model's width-aware sixth-power energy mean and is
verified directly against source diagonal and explicit PairIJ controls.

Molecular `special_bonds.lj` weights multiply the complete shifted energy
and force. Set topology/search on the outer mixture. `PeriodicImages`
includes all images and self-image cell work using current radii;
`ImageSpecialBonds` provides translated exclusions. The radius sum is
formed symmetrically before subtracting it from center distance.

## Changing radii, import and continuation

Radius changes can move a pair into or out of interaction range. Both
energy and the search bound use the prepared current state. Coupling
with [MDR plastic contacts](mdr.md) retains its history and energy
conventions. The validation uses zero LJ strength on overlapping contact
pairs and nonzero LJ interactions with a separate particle; exact
continuation includes growing radii, contact memory and spins.

`LammpsData.pair_coefficients("lj/expand/sphere", cutoff=...)` reads source
diagonal or PairIJ rows. A missing row cutoff needs a positive core-cutoff
fallback. JSON runs with an imported sphere system accept
`sphere_expanded_lj_mixture`, `lammps_coefficients="lj/expand/sphere"`,
and optional fallback `cutoff`. Radii and per-particle masses come from
the sphere data. Coefficients, sizes, mixing and bath/protocol phase are
embedded in checkpoints; original files may be removed after loading.

Sphere dynamics support NVE, NVT, NPT and Langevin baths, including
rotational Langevin forcing. Scalar evaluation uses the standard library;
array dynamics and checkpoints require NumPy.

## Validation and references

The [reproducible benchmark](../benchmarks/sphere_expanded_lj.py) retains
47 unchanged source controls, 611 source frames and 58 exact continuations.
Controls include all three mixing rules, both source shift modes,
uniform/typed and explicitly overridden laws, NVE/NVT/NPT, cutoff
crossings, tilted geometry and a primitive cell against 64 source
particles. Maximum force and independently corrected energy differences
are `1.99e-14` and `1.28e-15`; raw energy offsets up to `.000772080`
remain recorded. Nine independent force-work integrals agree within
`1.84e-16`. Fixed-radius NVE refinement ratios range from `3.99989`
to `3.99999`. Native controls additionally include nonzero spins and
four growing-radius MDR bath continuations. Tests check Cartesian/nine
affine work, live support changes, permutations, physical core domains,
fractional weights, image exclusions and deleted-input continuation.
[Measurements and portable decks](../benchmarks/results/sphere-expanded-lj/README.md).

Consulted the [sphere-expanded LJ manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_expand_sphere.rst),
[`PairLJExpandSphere`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_expand_sphere.cpp),
[shared mixing functions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair.cpp),
and the [OpenMP](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_lj_expand_sphere_omp.cpp)
and [KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_lj_expand_sphere_kokkos.cpp)
offsets at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
