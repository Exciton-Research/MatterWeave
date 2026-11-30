# YAFF cubic switches and Gaussian charge pairs

`YAFFPairs` / `yaff_pairs` implements source
`lj/switch3/coulgauss/long` and `mm3/switch3/coulgauss/long`, selected with
`model:"lj"` or `model:"mm3"`.

```text
Ulj = 4*epsilon*((sigma/r)^12-(sigma/r)^6)
Umm3 = epsilon*(184000*exp(-12*r/(2*sigma))-2.25*(2*sigma/r)^6)
Uvdw = Uraw*S3(r)
S3 = 1,                         r <= cutoff-width
     x^2*(3-2*x),               cutoff-width < r < cutoff
     0,                         r >= cutoff
x = (cutoff-r)/width
```

The switch is cubic and makes van der Waals energy and force continuous
at its endpoints. Width zero disables it; a width larger than the cutoff
retains the source's literal switch with a negative onset. Forces include
`Fraw*S3-Uraw*S3prime`. `energy_shift:true` subtracts the raw cutoff
energy only when width is zero, matching the source shift option. Positive
width already gives zero energy at the cutoff. Active LJ and MM3 inverse
power cores fail at coincident centers; zero epsilon bypasses them.

## Coefficients, mixing and charge radii

Rows are `(type_i,type_j,epsilon,sigma,gamma[,vdw_cutoff])`. Every type
requires a like-pair row. Missing unlike pairs are mixed. Epsilon and
gamma are nonnegative, sigma and cutoffs positive. A missing row cutoff
uses `cutoff` (default 3). `width` defaults to .5. `mix` accepts
`geometric`, `arithmetic` and `sixthpower`.

LJ epsilon/sigma/cutoff mixing follows the source standard mixing rules.
MM3 always uses geometric epsilon and arithmetic sigma, while its cutoff
uses the selected distance mixing. MM3 sigma is **half** the pair van der
Waals radius: `rv=2*sigma`. Thus mixed MM3 rv is the sum of the two
per-type radii supplied on like-pair rows. Unlike LJ, its sigma is not the
zero of the pair energy.

Like-pair gamma is a per-type Gaussian charge radius. The inverse pair
width is `beta=1/hypot(gamma_i,gamma_j)`. If both radii are zero, the pair
is treated as point charges. As in the source kernel, an explicitly
supplied **unlike gamma is ignored** when calculating the charge width;
it is retained in the coefficient record. Explicit unlike epsilon, sigma
and cutoff still override mixing. Native validates that derived inverse
radii remain finite.

## Electrostatics and cell work

The fully periodic direct Ewald solver uses `alpha` (default .5), `kmax`
(default 9), `dielectric` (default 1), and optional
`neutralizing_background:true`. Reciprocal, point-self and uniform
background contributions are per primary cell. There is no additional
Gaussian self energy, matching source KSpace conventions.

The two real-space charge contributions have **different cutoffs**:

```text
q_i*q_j/dielectric * (erfc(alpha*r)/r-(1-wc)/r),    r < coulomb_cutoff
-q_i*q_j/dielectric * wc*erfc(beta*r)/r,            r < vdw_cutoff
```

The second term applies to Gaussian pairs; it is omitted for point pairs.
`wc` is the molecular charge weight. The Gaussian correction follows the
van der Waals cutoff but is not multiplied by its cubic switch. Where
both cutoffs apply, the sum is `wc*G(beta,r)-G(alpha,r)`, with
`G(a,r)=erf(a*r)/r`. Native evaluates that finite limit at coincidence and
retains tiny erfc tails at large arguments. Ordinary van der Waals molecular
weights multiply only the switched van der Waals energy.

`coulomb_cutoff` defaults to the global van der Waals cutoff. Gaussian and
point real terms retain the source's strict, unswitched cutoff selection;
finite tail jumps can remain if cutoffs are too short. Forces and full
cell work differentiate the same energy inside each continuous region.
The conservative background virial is included for nonneutral cells.

Real distances use minimum images by default. `PeriodicImages` /
`periodic_images` adds complete real-space images and self-image cell
work, while reciprocal/self/background terms remain primary-cell sums.
Use image-specific molecular weights for these wrappers. Fully periodic
orthorhombic and triclinic cells, unwrapped positions, point/sphere/body
NVE/NVT/NPT/Langevin and exact continuation are supported. Native evaluates
serial analytic forces, including when NumPy integrates the dynamics.
Mesh, slab and distributed variants are outside this implementation.

## Imports and continuation

The [LJ example](../examples/yaff-lj.json) and
[MM3 example](../examples/yaff-mm3.json) import local source coefficient
and coordinate data. `lammps_coefficients` must match the selected model:
`lj/switch3/coulgauss/long` or `mm3/switch3/coulgauss/long`. Both
`Pair Coeffs` and complete `PairIJ Coeffs` are supported. Native run files
accept object or list potential forms and explicit coefficient arrays.
Numeric scalar parameters are normalized before calculation and checkpoint
serialization, including NumPy scalar inputs.

Parameters use consistent native units; no mass, energy or time conversion
is inferred from a data-file title. MM3 nonbonded ratios use their supplied
radii directly, independently from the Angstrom setting of
[MM3 bonds](mm3-bonds.md).

Checkpoints embed the normalized input coefficients and all mixing,
charge, switch and integration settings. A loaded protocol can continue
after its original run and coordinate files are deleted.

## Validation and source arithmetic

The [benchmark](../benchmarks/yaff_pairs.py) and
[archive](../benchmarks/results/yaff-pairs/README.md) retain 84 matched-input
source controls, 444 frames and 78 exact native continuations. Cases cover
both dispersion models, all three mixing rules, positive/zero/oversized
switch width, energy shifts, distance scans, point/mixed Gaussian radii,
ignored unlike gamma, molecular exclusions and primitive image cells.
Forty-eight native point/sphere/body ensembles cover four baths including
Langevin. Independent checks include 1512 high precision dispersion and
Gaussian radial controls, Cartesian gradients, all nine cell changes,
charged background work, imports and deleted-source protocols.

Source uses a polynomial erfc approximation and the rounded Gaussian
force coefficient `1.12837917`; native uses the standard math functions
and `2/sqrt(pi)` to differentiate its energy. Raw source energy and force
differences reach `9.00e-9` and `6.67e-9`. Independent reconstruction of
these source choices leaves residuals at most `1.08e-14` in energy and
`2.31e-13` in force. Raw trajectories and all corrections are retained.

Base source Ewald also omits the volume derivative of its nonneutral
background energy from global pressure. Charged primitive-cell controls
retain a raw pressure difference about `.00937483`; including that known
source convention in the diagnostic reconstruction leaves pressure
residual at most `1.12e-15`. Native follows its energy derivative.

A separate cutoff audit retains a one-atom cell with length 1.7 and real
cutoff 3.4. Ghost-coordinate subtraction puts one axial source image just
inside the strict cutoff, while the native lattice vector lies exactly
on it. The unswitched point real term therefore adds source energy
`.000190700350499` and one diagonal pressure contribution
`.000294101600583`. Independent reconstruction agrees within `1.28e-17`.
Matched primitive controls use length 1.73 to keep images away from this
discontinuous cutoff tie. Source files are unchanged.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[`pair_lj_switch3_coulgauss_long.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_switch3_coulgauss_long.rst),
[`pair_lj_switch3_coulgauss_long.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/pair_lj_switch3_coulgauss_long.cpp),
[`pair_mm3_switch3_coulgauss_long.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/pair_mm3_switch3_coulgauss_long.cpp),
and [`ewald.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald.cpp). The matching OPENMP and
KOKKOS copies use the same switching and charge-width conventions;
reference numerical runs use serial base styles with source Coulomb
tables disabled.
