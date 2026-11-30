# MOF-FF damped Buckingham and Gaussian charges

`DampedBuckingham` / `damped_buckingham`, `MOFFFPairs` / `mofff_pairs`,
and `CosineBuckinghamAngles` / `cosine_buckingham_angles` provide the
MOF-FF dispersion, Gaussian electrostatics and explicit angle endpoint
interactions.

```text
Ubuck(r) = A*exp(-decay*r) - C*r^8/(r^14+D)
G(a,r) = erf(a*r)/r
Uangle(theta) = K*(1+cos(m*theta-phase)) + Ubuck(r13)
```

The inspected source uses **D/r^14** in the denominator of its inverse
sixth-power attraction, giving the equation above and a finite r^8
attractive core when D is positive. The inspected manual prints D*r^14;
that expression does not describe the source. The exponential coefficient
`decay` multiplies distance, unlike the length `rho` in ordinary Buckingham.
D has units of length to the fourteenth power. Native accepts signed A/C,
positive decay, and nonnegative D; D zero restores ordinary dispersion.

An optional quintic switch multiplies the Buckingham energy. With onset
ratio `smooth` (default .9), x=(r-smooth*cutoff)/((1-smooth)*cutoff):

```text
S = 1,                         r <= smooth*cutoff
    1-10*x^3+15*x^4-6*x^5,     smooth*cutoff < r < cutoff
    0,                         r >= cutoff
Fswitched = Fraw*S - Uraw*dS/dr
```

Ratios lie between zero and one. One disables smoothing. Native evaluates
factored normalized polynomials near the cutoff and logarithmic radial
ratios for extreme D/r^14. It skips inactive terms and unused cutoff
tails. A nonzero repulsive exponential has a radial cusp at coincident
centers; active undefined forces fail explicitly. A purely damped
attraction has zero energy and force at coincidence.

## Typed charges and molecular weights

MOF-FF pair `coefficients` rows are
`(type_i,type_j,A,decay,C,D,gaussian_width[,vdw_cutoff])`. Every evaluated
type pair is explicit; no mixing is inferred. A missing row cutoff uses
`cutoff`. `coulomb_cutoff` defaults to that global cutoff and remains
independent of per-pair dispersion cutoffs. Charges come from the state,
and `dielectric` defaults to one. Widths are nonnegative; zero disables
the unscreened Gaussian interaction for that pair.

For `method:"dsf"`, Gaussian charge energy is shifted to zero energy and
force at the charge cutoff R:

```text
q_i*q_j/dielectric * (G(a,r)-G(a,R)+(r-R)*Fgaussian(a,R))
Fgaussian = -dG/dr
```

Molecular corrections follow the source: subtract
`(1-coul_weight)*q_i*q_j/(dielectric*r)` inside the charge cutoff.
This is not simple multiplication of the shifted Gaussian kernel. As in
the source finite-range neighbor list, a pair with **both** dispersion and
charge weights zero is omitted altogether. DSF's force shift can introduce
a cusp at coincidence; the native implementation rejects active undefined
forces. Gaussian values and forces themselves use their analytic limits
and a small-distance series.

For `method:"long"`, direct Ewald reciprocal/self/background terms combine
with real energy `G(pair_width,r)-G(alpha,r)` inside the charge cutoff.
`alpha` (default .5) is the positive Ewald splitting parameter, and `kmax`
(default 9) is the positive integer cubic reciprocal range. Periodic cells
must be fully periodic; nonneutral systems require
`neutralizing_background:true`. No Gaussian self energy is added, matching
the source point-KSpace convention. `coulomb_smooth` optionally switches
the real difference and defaults to one. The molecular correction is
`-(1-coul_weight)*G(pair_width,r)` outside that switch, inside the real
cutoff. Native differentiates this same energy, including its correction.
Long-range pairs remain present when both molecular weights are zero.

Numeric scalar parameters are normalized before calculation and checkpoint
serialization, including NumPy scalar inputs.

Both models include full conservative cell work. They use minimum-image
real distances by default; `PeriodicImages` / `periodic_images` adds all
real-space images, including self images and their cell virial. The
reciprocal/self/background contributions remain per primary cell. Use
image-specific molecular weights for image wrappers. Direct reciprocal
sums are serial; mesh, slab and distributed variants are outside this
implementation.

## Angles, imports and continuation

Angle `coefficients` are `(angle_type,K,m,phase_radians)`, with signed K
and positive 32-bit integer m. `pairs` supplies the same explicit rows as
MOF-FF pair coefficients. The endpoint core uses only their Buckingham
part with the angle's own `smooth`/`cutoff`; charge width is retained as
part of the shared row format. The endpoint distance is the difference
of the two unfolded angle arms. Set the ordinary pair's 1-3 dispersion
weight to zero to avoid counting this core twice. Nonstationary collinear
angular cusps fail; phases that are integer multiples of pi have analytic
stationary endpoint limits. Zero K bypasses unused angular geometry.

The [DSF example](../examples/mofff-dsf.json) and
[Ewald example](../examples/mofff-long.json) import source coordinates,
`PairIJ Coeffs`, topology and `cosine/buck6d` angle coefficients. Native
converts source angle degrees to radians and preserves multiplicity as an
integer. Pair import `lammps_coefficients` must match
`buck6d/coul/gauss/dsf` or `buck6d/coul/gauss/long` and the selected method.
Both JSON potential forms also accept explicit rows. Checkpoints embed all
parameters and topology, allowing original coordinate/run files to be
deleted after loading. Point/sphere/body NVE/NVT/NPT/Langevin dynamics
support exact continuation. The standalone Buckingham law also works in
`RadialMixture` and image wrappers, with ordinary native cutoff modes.

## Validation and explicit source differences

The [benchmark](../benchmarks/mofff.py) and
[archive](../benchmarks/results/mofff/README.md) retain 64 matched controls,
352 source frames, 60 exact native continuations and 192 independent
90-digit radial/Gaussian checks. Tests check Cartesian forces, all nine
cell deformations, molecular weights, coincidence, primitive images,
imports and deleted-file protocols. Three NVE refinement series have drift
ratios approaching four. Thirty-six native ensembles cover all four baths
and three particle geometries.

Raw Gaussian-long forces differ by up to `4.58e-10` in these controls:
source uses the rounded coefficient `1.12837917`, while native uses
`2/sqrt(pi)` to differentiate its energy. The benchmark predicts the
resulting force and virial difference independently; remaining force
residual is at most `1.03e-13`. It retains raw and reconstructed results.

Two source smoothing inconsistencies are audited separately. The source
endpoint-angle core uses `Fraw*S + Uraw*Sprime/r`, whereas differentiating
its energy gives native `Fraw*S - Uraw*Sprime`. The audited Cartesian force
difference is `.0213366`. Source Gaussian-long molecular correction forces
are multiplied by S while the corresponding energy correction is outside
S; native differentiates that unswitched energy correction. Three audited
weights produce raw force differences up to `.00409380`. Independent
reconstruction agrees within `4.12e-14`. These audits are not presented as
matching source trajectories in the affected transition regions. Source
files are unchanged.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[`pair_buck6d_coul_gauss.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_buck6d_coul_gauss.rst),
[`angle_cosine_buck6d.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine_buck6d.rst),
[`pair_buck6d_coul_gauss_dsf.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOFFF/pair_buck6d_coul_gauss_dsf.cpp),
[`pair_buck6d_coul_gauss_long.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOFFF/pair_buck6d_coul_gauss_long.cpp),
and [`angle_cosine_buck6d.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOFFF/angle_cosine_buck6d.cpp).
The OPENMP angle copy shares the endpoint smoothing expression; OPENMP
and KOKKOS Gaussian-long copies share the rounded force coefficient and
switched special correction. Numerical reference runs use the serial base
styles.
