# Beck, Pirani and Wang-Frenkel radial potentials

`Beck` / `beck`, `Pirani` / `pirani`, and `WangFrenkel` / `wang_frenkel`
add three analytic radial laws, explicit typed mixtures, source coefficient
imports and complete periodic pair images. Forces differentiate their
reported native energies. Parameters and distances use consistent native
units; no energy, length or time conversion is inferred.

## Beck softened dispersion

```text
s = r^2 + core^2
U = amplitude*exp(-alpha*r-beta*r^6)
    - dispersion/s^3*(1+(2.709+3*core^2)/s)
```

Constructor order follows source A, B, a, alpha, beta, cutoff. Amplitude
and dispersion may be signed, and either sign of core gives the same
squared core. Alpha and beta must be nonnegative in the native decay
model. The literal 2.709 follows the source convention; it is not
silently rescaled to another coordinate unit. A zero dispersion coefficient
bypasses its inverse powers. A zero amplitude bypasses its exponential.

With nonzero core and alpha zero, coincident centers have a finite energy
and zero force. Native supports that smooth limit. An active exponential
with nonzero alpha has a radial cusp at coincidence and fails explicitly.
Unsoftened active inverse powers also fail there. Logarithmic products
retain representable forces when an unscaled exponential underflows,
including cases whose final energy itself rounds to zero.

## Pirani improved Lennard-Jones

```text
x = r/length
n = alpha*x^2 + beta
U = epsilon*(gamma/(n-gamma)*x^(-n)-n/(n-gamma)*x^(-gamma))
```

Coefficients follow source alpha, beta, gamma, Rm, epsilon, cutoff;
`length` is Rm. Native requires nonnegative alpha/epsilon and positive
beta/gamma/length. Rm is the equilibrium distance and the unshifted energy
there is `-epsilon`. With alpha zero, beta 12 and gamma 6, this is LJ 12-6
with `sigma=Rm*2^(-1/6)`. Alpha 4, beta 8 and gamma 6 has the same
curvature there, `72*epsilon/Rm^2`. Gamma choices used for neutral or
ionic fits do not add explicit charge interactions; compose a charge law
separately when needed.

Native evaluates the full variable-exponent derivative, including dn/dr.
It regularizes the removable n=gamma denominator with exponential
remainders. At that point the energy is

```text
U = -epsilon*x^(-gamma)*(1+gamma*log(x))
```

The force limit also includes the derivative of n when alpha is nonzero.
Thus both a crossing at one distance and the alpha-zero, beta=gamma
logarithmic potential remain defined. The source returns nonfinite energy
and forces in these audited cases. Native does not replace the denominator
with a fitted tolerance. Active centers must have positive separation;
zero epsilon bypasses unused geometry.

## Wang-Frenkel finite wells

```text
p = 2*mu
Q = (cutoff/sigma)^p
A = 2*nu*Q*((1+2*nu)/(2*nu*(Q-1)))^(2*nu+1)
U = epsilon*A*((sigma/r)^p-1)*((cutoff/r)^p-1)^(2*nu), r < cutoff
U = 0,                                                     r >= cutoff
```

Constructor/source coefficient order is epsilon, sigma, **nu, mu**,
cutoff. Epsilon is nonnegative, sigma positive, cutoff greater than sigma,
and both exponents are positive 32-bit integers. The minimum has energy
`-epsilon` and is exposed as `potential.minimum`:

```text
rmin = cutoff*((1+2*nu)/(1+2*nu*(cutoff/sigma)^(2*mu)))^(1/(2*mu))
```

The inspected manual prints 2*nu on cutoff/sigma in its minimum formula.
Differentiating the source energy gives 2*mu as above; cases with unequal
mu/nu verify the stationary distance and well depth against the source.
Energy vanishes as `(cutoff-r)^(2*nu)` and force as
`(cutoff-r)^(2*nu-1)`. Native uses stable differences and logarithmic
normalization instead of multiplying an overflowing power by an
underflowing normalization. Tiny tails just inside the cutoff are retained.
Active centers must have positive separation; zero epsilon bypasses them.

## Inputs, shifts and dynamics

Start with the [Beck](../examples/beck.json),
[Pirani](../examples/pirani.json), or
[Wang-Frenkel](../examples/wangfrenkel.json) imported example. Standalone
JSON keys accept the constructor fields above. All three also work as
children of `RadialMixture` / `radial_mixture`. Source coefficient import
uses `lammps_coefficients:"beck"`, `"lj/pirani"` or `"wf/cut"` on that
mixture. Both `Pair Coeffs` and complete `PairIJ Coeffs` are supported;
all evaluated type pairs must be explicit, with no inferred mixing.
Wang-Frenkel source exponent tokens remain integers after conversion.

Native cutoff modes are `none`, `energy_shift` and `force_shift`.
Source Beck comparisons use none; additional native shifts are explicit
extensions. Source Pirani supports energy shifting. Wang-Frenkel has zero
energy and force at the cutoff already, so its native shifts leave the
law unchanged. Molecular weights and neighbor search work on standalone
models or on their typed mixture. `PeriodicImages` / `periodic_images`
adds complete real-space images and self-image cell work, with
image-specific molecular weights when needed.

All forces include complete cell virial. Point/sphere/body NVE/NVT/NPT
and Langevin support exact native continuation. Scalar numeric parameters
are normalized for calculation and serialization, including NumPy scalar
inputs. Checkpoints embed all coefficients and settings. Imported
protocols can continue after their original coordinate/run files are
deleted. The implementation uses serial analytic forces, including with
NumPy integration; source accelerator and rRESPA implementations are
outside this native feature.

## Validation and source limits

The [benchmark](../benchmarks/special_radial.py) and
[archive](../benchmarks/results/special-radial/README.md) retain 113 matched
source controls, 473 frames, 162 exact native continuations and three
separate source-limit audits. Matched profiles include signed Beck
strengths/core, smooth Beck cores, Pirani LJ and ion-like forms, an
exponent-crossing model away from its singular distance, unequal
Wang-Frenkel powers, minima, cutoff approaches, energy shifts, NVE/NVT/NPT
and primitive image cells. No energy, force or pressure correction is
applied. Maximum energy and force differences are `1.51e-14` and `5.41e-13`.

There are 119 independent 100-digit radial controls. Maximum scaled
energy/force error is `1.56e-14`. Relative errors in Wang-Frenkel's tiny
cutoff tails remain below `4.05e-14`. Tests also check Cartesian gradients,
all nine affine cell changes, independent lattice sums, source imports,
NumPy scalar parameters and exact continued protocols. There are 132
additional native particle/bath controls across the three cutoff modes
and Pirani's removable-limit cases. Eleven NVE refinement series have
energy-drift ratios between `3.9996` and `4.0001`.

At the audited Pirani crossing, native energy `1.72710646669` and radial
force `15.3502898665` agree with independent calculus; source returns NaN.
The constant-exponent limit is similarly finite natively. Source Beck
reports finite energy but NaN forces at its smooth overlap; native gives
energy `-.903012225281` and zero force. Audit decks, dumps and nonfinite
source values are retained separately from matched controls. Source files
are unchanged.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[`pair_beck.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_beck.rst),
[`pair_lj_pirani.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_pirani.rst),
[`pair_wf_cut.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_wf_cut.rst), and the corresponding
[`Beck`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_beck.cpp),
[`Pirani`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_pirani.cpp) and
[`Wang-Frenkel`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_wf_cut.cpp) source files.
The matching accelerator force expressions were inspected; numerical
comparisons use the serial base styles with Verlet integration.
