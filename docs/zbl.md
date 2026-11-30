# Switched nuclear collision pairs

`ZBL` / `zbl` and `ZBLMixture` / `zbl_mixture` evaluate screened nuclear
repulsion with the source quartic cutoff correction. Energy, force and
curvature reach zero continuously at the outer cutoff. Both models
support full cell work, molecular/image weights, scalar evaluation,
point/sphere/ellipsoid dynamics and exact checkpoint continuation.
The [complete example](../examples/zbl.json) includes an explicit cross-pair
nuclear assignment.

```python
from matterweave import ZBL, ZBLMixture

pair = ZBL(z1=6., z2=8., inner=1., cutoff=3.2)
mixed = ZBLMixture(((1,1,6.,6.), (2,2,8.,8.)), inner=1., cutoff=3.2)
```

Nuclear charges, `inner`, `cutoff`, `coulomb_constant` and `angstrom`
must be finite and positive, with `inner < cutoff`. Active overlapping
centers are rejected. The default Coulomb prefactor and Angstrom length
are one, matching source reduced units. For other units supply
`coulomb_constant=qqr2e*qelectron^2` and the length of one Angstrom as
`angstrom`. [Pinned physical conversion values](zbl-expressions.md#explicit-unit-conversion)
are also validated against source collision functions.

## Energy and cutoff correction

Let `V(r)` be the [unswitched ZBL kernel](zbl-expressions.md), scaled by
the supplied Coulomb and length constants. Let `R=cutoff`, `I=inner`,
`d=R-I`, with primes denoting distance derivatives. The complete energy is

```text
A = (-3*V'(R) + d*V''(R))/d^2
B = ( 2*V'(R) - d*V''(R))/d^3
C = -V(R) + d*V'(R)/2 - d^2*V''(R)/12

E(r) = V(r) + C                         for r <= I
E(r) = V(r) + C + A*(r-I)^3/3
                 + B*(r-I)^4/4          for I < r < R
E(r) = 0                               for r >= R
F(r) = -dE/dr
```

The energy offset applies inside the inner radius as well. The model
already supplies its complete switch; it has no separate `cutoff_mode`.
`search` accepts `auto`, `all` or `cell`.

Close to the outer cutoff, native evaluation subtracts the kernel's
Taylor terms before summation and evaluates the remaining series.
This preserves cubic energy and quadratic force limits instead of
subtracting nearly equal finite terms. A dimensionless switch also
supports narrow positive switching intervals. Source direct subtraction
can leave a small negative residual in this limit; the benchmark retains
both source values and independent 100-digit references.

## Type mixing, weights and import

Mixture coefficient rows are `[type1,type2,z1,z2]`. Like-type nuclear
charges must agree, and each declared type requires a diagonal row.
Missing unlike pairs use the two diagonal nuclear charges. An explicit
cross row overrides that pair only. There is no geometric/arithmetic
mixing option. `RadialMixture` also accepts `ZBL` children with their own
inner/outer radii and unit constants.

Native `special_bonds.lj` weights multiply the complete energy and force.
This is an explicit extension: source ZBL ignores fractional molecular
weights for pairs retained in its neighbor list. The serial and OpenMP
loops discard the special-neighbor bits, KOKKOS sets all factors to one,
and GPU kernels likewise omit fractional scaling. The source audit uses
weight `.2`: source energy is `.5355901993570423`, the native unweighted
energy is the same, and native weighted energy is `.10711803987140847`.
Source trajectory comparisons use unit weights. Fully excluded source
neighbors depend on its neighbor-list settings; native zero LJ weights
exclude the pair explicitly.

`PeriodicImages` sums all supported images and self-image cell work.
Use `ImageSpecialBonds` for translated exclusions; molecular weights
belong on the outer mixture or image wrapper as applicable.

`LammpsData.pair_coefficients("zbl")` reads source `Pair Coeffs` or
`PairIJ Coeffs` with two nuclear charges per row. Supply the global
inner/outer radii separately. A JSON run with an imported system accepts
`style="zbl_mixture"`, `lammps_coefficients="zbl"`, `inner` and `cutoff`.
Unit constants also remain explicit. Imported rows and explicit cross
overrides are embedded in checkpoints, including deleted-input protocol
continuation.

## Validation and references

The [reproducible benchmark](../benchmarks/zbl.py) retains 41 unchanged
source controls, 545 source frames and 54 exact continuations. Thirty
source trajectories cover uniform, mixed and explicitly overridden
nuclei, three inner radii, NVE/NVT/NPT and outward cutoff crossings.
A primitive cell is compared with 64 source particles. Main trajectory
force and energy differences are at most `3.00e-14` and `6.67e-15`.
Thirty independent switched energy/force calculations agree within
`3.58e-14` relative. Nine cutoff controls, including a narrow switch
and nano units, agree with independent 100-digit values within `6.67e-16`
relative. NVE refinement ratios lie between `4.000008` and `4.000056`.
Tests additionally check Cartesian/nine affine work, import schemas,
fractional weights, self-image exclusions and exact continuation for
all three particle geometries under NVE/NVT/NPT/Langevin.
[Measurements and portable decks](../benchmarks/results/zbl/README.md).

Consulted the [ZBL manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_zbl.rst),
[`PairZBL`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zbl.cpp),
[shared constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zbl_const.h),
and the [OpenMP](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_zbl_omp.cpp),
[KOKKOS](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_zbl_kokkos.cpp)
and [GPU](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/lib/gpu/lal_zbl.cu)
variants at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
