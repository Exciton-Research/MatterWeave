# Nonlinear, generalized FENE and effective bonds

Five typed bond models add finite-deviation nonlinear springs,
generalized FENE repulsive cores, shifted harmonic wells with/without
a cutoff, and Gaussian-distribution effective bonds. They supply
analytic forces, complete cell work, imported coefficients and exact
continuation. The [complete example](../examples/bond-extensions.json)
combines synthetic laws to demonstrate composition, not a material fit.

Every `bonds` row is `[i,j,type]` with distinct persistent IDs.
Coefficient rows start with a positive type label. Bond reversal
preserves the energy. Other pair interactions and molecular exclusions
are specified separately.

| Class / run-file style | Coefficients after `type` |
| --- | --- |
| `GeneralizedFENEBonds` / `fene_nm_bonds` | `K,Rmax,E0,r_min,n,m` |
| `NonlinearBonds` / `nonlinear_bonds` | `epsilon,r0,lambda` |
| `ShiftedHarmonicBonds` / `shifted_harmonic_bonds` | `Umin,r0,r_ref` |
| `CutShiftedHarmonicBonds` / `cut_shifted_harmonic_bonds` | `Umin,r0,rc` |
| `GaussianBonds` / `gaussian_bonds` | `kBT,[[A,width,center],...]` |

## Generalized FENE and source energy offset

The finite spring is `-.5*K*Rmax**2*log(1-(r/Rmax)**2)`.
For `r < r_min`, add the repulsive generalized core

```text
E_core = E0/(n-m)*(m*(r_min/r)**n-n*(r_min/r)**m)+E0
F_core = E0*n*m/(n-m)/r*((r_min/r)**n-(r_min/r)**m)
```

Outside that core both terms are zero. Positive unequal exponents may
be supplied in either order; swapping them preserves the law. `K`,
`Rmax` and `r_min` are positive, and `E0` is nonnegative. The `12,6`
case with `r_min=2**(1/6)*sigma` equals ordinary native FENE.

The pinned source `fene/nm` omits the final `+E0`, so its reported core
energy jumps by `E0` at the core minimum. Native retains the source
force and adds the constant to make energy continuous. This differs
from raw source potential energy by `E0` for every active core. The
benchmark records the original energies, independent offsets and
controls crossing that boundary. No source code is changed.

Close powers use an exponential difference; a convergent series preserves
the quadratic energy near the core minimum. Independent 90-digit
references include powers separated by about `1e-12` and core distances
within `1e-12` of the minimum. No subtraction of nearly equal large
normalized energies is required.

Native keeps the mathematical spring domain `r < Rmax` and rejects
larger distances. Source clamps its logarithm near extreme extension;
native does not copy that energy/force regularization. An active
repulsive core rejects coincident centers. With zero core depth, the
spring has a smooth zero-force origin.

## Nonlinear and shifted harmonic laws

`NonlinearBonds` uses `epsilon*(r-r0)**2/(lambda**2-(r-r0)**2)`.
`epsilon` and `r0` are nonnegative and `lambda` is positive. The
physical branch is `abs(r-r0) < lambda`; native rejects both poles and
the disconnected exterior branches. The source evaluates the rational
formula directly without that domain restriction.

Shifted harmonic energy is
`Umin*((r-r0)**2/(r_ref-r0)**2-1)`. `Umin` and `r0` are nonnegative;
the positive reference distance must differ from `r0`. The cut variant
uses `rc` as that reference and is zero for `r > rc`. At `rc` it retains
the inner force; the force has a jump there. The bond graph is retained,
so a bond that returns inside the cutoff becomes active again. Molecular
exclusions also retain their written graph. This is not permanent bond
deletion. Source/native crossing controls preserve these conventions.

## Gaussian effective bonds and units

For components with positive `A,width` and nonnegative centers,

```text
E = -kBT*log(sum(A/(width*sqrt(pi/2))*exp(-2*((r-center)/width)**2)))
```

`kBT` is a fixed nonnegative energy parameter, not the current thermostat
temperature. Native Boltzmann conversion is one. The source Gaussian
coefficient is temperature and multiplies the selected unit system's
Boltzmann constant. Thus direct coefficient import matches reduced
`units lj`; for physical-unit data convert that coefficient to `kB*T`
before native use. Data files do not carry a unit-system declaration.

Native log-sum-exp evaluation preserves finite far-tail energies and
normalized force weights even when every ordinary Gaussian underflows.
The source directly sums exponentials and applies a small-denominator
force clamp; native retains the exact effective energy and derivative.
The analytic single-Gaussian tail at distance `50` remains finite and
is independently checked. Coincident centers are accepted only when
the radial derivative is zero; otherwise their force direction is
undefined and rejected.

## Import, continuation and validation

All five models accept imported molecular topology, with matching
`lammps_coefficients` values `"fene/nm"`, `"nonlinear"`,
`"harmonic/shift"`, `"harmonic/shift/cut"` or `"gaussian"`.
Gaussian's source component count is validated and removed; native
stores the component triples explicitly. Topology, coefficients and
bath/protocol phase are embedded for exact continuation without the
original files. Point, sphere and ellipsoid centers support NVE, NVT,
NPT and Langevin baths. Scalar evaluation needs the standard library.

The [benchmark](../benchmarks/bond_extensions.py) retains 55 unchanged
source controls, 535 frames and 90 exact continuations. It covers all
laws, source imports, core/cutoff crossings, both exponent orders and
NVE/NVT/NPT. Independent radial references agree within `2.17e-15`
scaled error; stable core references agree within `3.32e-16` relative
error. NVE energy drift decreases fourfold under timestep halving.
Tests also cover Cartesian/nine affine derivatives, molecular image
changes, arbitrary IDs/order, smooth origins, singular domains and
deleted-file staged continuation.
[Measurements and portable decks](../benchmarks/results/bond-extensions/README.md).

Consulted manuals and corresponding `src/EXTRA-MOLECULE/bond_*.cpp`
implementations at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[FENE/nm](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_fene.rst),
[nonlinear](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_nonlinear.rst),
[shifted harmonic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_harmonic_shift.rst),
[cut shifted harmonic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_harmonic_shift_cut.rst),
and [Gaussian](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/bond_gaussian.rst).
The [FENE/nm source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/bond_fene_nm.cpp)
contains the documented core offset and extension clamp.
