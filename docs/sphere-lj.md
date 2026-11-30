# Lennard-Jones forces from live sphere diameters

`SphereLennardJones` / `sphere_lj` and `SphereLennardJonesMixture` /
`sphere_lj_mixture` implement source `lj/cut/sphere`. The current radii of
the two particles determine their LJ diameter and physical cutoff:

```text
sigma_ij = 2*sqrt(radius_i*radius_j),        geometric mixing
sigma_ij = radius_i+radius_j,               arithmetic mixing
cutoff_ij = cutoff_ratio_ij*sigma_ij
U = 4*epsilon_ij*((sigma_ij/r)^12-(sigma_ij/r)^6), r < cutoff_ij
```

Sigma is the LJ zero crossing. The minimum is at `2^(1/6)*sigma`.
Diameters scale the entire LJ law. This differs from shifting the
distance by a surface gap, which is provided separately by
`SphereExpandedLennardJones`.

## Parameters, mixing and cutoff modes

The uniform constructor accepts `epsilon=.3`, `cutoff_ratio=2.5`,
`mix='geometric'`, `cutoff_mode='none'`, `search='auto'`, and optional
`special_bonds`. Epsilon is nonnegative and cutoff ratio is positive.
Both geometric and arithmetic diameter mixing are supported. Source and
native reject sixthpower mixing for this model.

The typed constructor takes `coefficients` with rows
`(type_i, type_j, epsilon [, cutoff_ratio])`, followed by the same other
settings. An omitted row ratio uses the constructor's ratio. Like rows
are required for every type. Missing unlike epsilons use the geometric
mean under either mixing rule; unlike cutoff ratios use the selected
geometric or arithmetic rule. Explicit unlike rows override those values.
Current particle radii always determine sigma, even with an explicit
unlike energy or ratio.

Native cutoff modes are none, energy_shift and force_shift. Energy shift
subtracts the actual pair energy at ratio*sigma and matches source
`pair_modify shift yes`. Force shift additionally subtracts the cutoff
force and adds its conservative linear energy correction. It is a native
extension. The factored energy-shift difference retains the LJ zero
crossing and small cutoff tails; shifted inverse-power remainders retain
the quadratic energy and linear force tails of force shift. Logarithmic
amplitudes and distance ratios avoid forming overflowing unscaled powers.

`radial(r, radius_i, radius_j, first=1, second=1)` returns the actual
shifted pair energy and outward radial force. Zero-radius limits are supported by this
scalar law: geometric mixing then gives zero interaction; arithmetic
mixing can retain the other particle's diameter. Native `State` continues
to require positive radii for sphere dynamics. All evaluated systems
must supply actual sphere radii; ellipsoid semiaxes are not substituted.
Active LJ centers fail at overlap. Zero epsilon or zero mixed diameter
returns zero without using the core geometry.

## Live support, images, weights and continued runs

`interaction_cutoff(state)` recomputes the largest physical cutoff from
the current radii and pair coefficients. Every evaluation uses this bound
and then the actual cutoff of each pair. Changing radii can bring a
previously absent pair into range. Radius changes are explicit physical
inputs; the potential does not supply a radius evolution law.

Nearest-image evaluation uses the standard native cell-size requirement.
`PeriodicImages` sums all finite-range images, including skewed cells and
self pairs. Self images retain energy and cell work with zero net primary
center force. The cutoff ratio is dimensionless, so these classes are
composed as full potentials rather than children of a fixed-distance
RadialMixture.

Ordinary molecular weights multiply the complete shifted energy and force
using the LJ channel. Coulomb weights do not affect this model. Complete
image sums use ImageSpecialBonds to select physical translated weights.
All Cartesian forces and cell virials differentiate the reported energy
while holding intrinsic radii fixed. Central forces add no sphere torque.
Sphere NVE/NVT/NPT and Langevin runs preserve rotation and support exact
native continuation.

`read_lammps_data(...).pair_coefficients('lj/cut/sphere', cutoff_ratio)`
reads Pair Coeffs or PairIJ Coeffs with epsilon and an optional ratio.
A supplied row ratio takes precedence over the global import ratio.
JSON `sphere_lj_mixture` accepts `lammps_coefficients: 'lj/cut/sphere'`
along with a sphere system file. Both JSON forms embed the resolved
coefficients, actual radii and continuation controls. See the
[typed example](../examples/sphere-lj.json) and
[uniform example](../examples/sphere-lj-uniform.json).

## Validation and references

The [benchmark](../benchmarks/sphere_lj.py) and
[archive](../benchmarks/results/sphere-lj/README.md) retain 72 matched
LAMMPS controls, 792 source frames and 84 exact native continuations.
Controls cover both diameter rules, uniform/typed coefficients, explicit
unlike overrides, individual cutoff ratios, both source energy modes,
polydisperse dimers, primitive orthogonal/skewed images and sphere
NVE/NVT/NPT. Maximum energy, force and pressure differences are
`5.00e-16`, `3.17e-15` and `6.25e-17`. Raw source energies are compared
directly, with no fitted correction.

There are 194 independent 110-digit or exact analytic controls. The
high-precision laws use the binary mixed sigma and physical cutoff as
inputs, retaining tiny shifted tails independently of their calculation.
Maximum relative error is `3.74e-14`. Two extreme-scale controls use
length/energy scales 1e-200 and 1e200 with compensating masses: both retain
zero energy at sigma and force 24 within `3.34e-15` relative error.
Ordinary neighbor search uses robust distances when squaring its cutoff
would underflow or overflow. Complete image enumeration retains its
existing finite squared-cutoff domain.

Tests check nonzero Cartesian forces, all nine affine cell changes,
live radius changes across neighbor support, cutoff tails, molecular
channels, explicit translated-image work, coefficient imports, both JSON
forms and continued staged runs after deleting input files. Twenty-four
additional native sphere/bath controls include all three cutoff modes,
spin and Langevin. Two NVE timestep series have energy-drift ratios
`3.99989` to `3.99999`.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_cut_sphere.rst),
[serial implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_cut_sphere.cpp),
[OPENMP variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/OPENMP/pair_lj_cut_sphere_omp.cpp), and
[KOKKOS variant](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/pair_lj_cut_sphere_kokkos.cpp).
