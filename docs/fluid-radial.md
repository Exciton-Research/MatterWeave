# Born/Gaussian, Pedone and reference-fluid pairs

`BornGaussian` / `born_gaussian`, `Pedone` / `pedone`,
`UhlenbeckFord` / `uhlenbeck_ford` and `HarmonicRepulsion` /
`harmonic_repulsion` add four conservative pair laws. Parameters use
consistent native energy and length units, with no implicit conversion.
All laws have a finite cutoff and support explicit typed mixtures, source
coefficient imports, molecular weights and complete periodic images.

## Born-Mayer repulsion with a Gaussian well

```text
U = amplitude*exp(-alpha*r)-attraction*exp(-beta*(r-center)^2)
```

Constructor/source order is amplitude, alpha, attraction, beta, center,
cutoff. Strengths and center may be signed; native alpha and beta are
nonnegative decay parameters, including zero. This is source `born/gauss`,
distinct from `BornMayerHuggins` / `born`, which already implements
exponential repulsion with inverse sixth/eighth powers.

Forces include the derivative of the displaced Gaussian. Logarithmic
products preserve representable forces when an unscaled exponential
underflows. A constant exponential plus a Gaussian centered at zero has
a smooth overlap with zero force. Other active radial cusps at overlap
fail explicitly.

## Pedone non-Coulomb interactions

```text
t = exp(-alpha*(r-length))
U = depth*(t*t-2*t)+repulsion/r^12
```

Constructor/source order is depth, alpha, length, repulsion, cutoff.
Native depth, alpha and repulsion are nonnegative; length is finite and
may be signed. The source calls the final coefficient C0 in its coefficient
list and B0 in the energy equation. Here `repulsion` is the multiplier of
`r^-12`, with dimensions energy times length to the twelfth power.
Zero repulsion bypasses the inverse power. Zero alpha gives constant
Morse energy `-depth` and zero Morse force.

This is the non-Coulomb part of source `pedone` / PMMCS. Compose with
`Coulomb`, `Ewald` or a mesh charge model when the full ionic force field
requires electrostatics. That term supplies the global dielectric and
Coulomb conversion convention. The Morse contribution alone has its
stationary well at length; adding the inverse power moves the minimum.
Native evaluates the Morse force through exponential remainders so it is
exactly zero at length when repulsion is zero.

## Uhlenbeck-Ford fluid

```text
x = (r/sigma)^2
U = -epsilon*log(1-exp(-x))
F = 2*epsilon*r/sigma^2/(exp(x)-1)
```

Constructor/source order is epsilon, sigma, cutoff. Epsilon is nonnegative
and sigma positive. Epsilon is an energy supplied by the caller; it may
represent p*kB*T, but a thermostat does not change it automatically. This
implements the fixed-parameter source `ufm` law. Source `fix adapt`
parameter/scale schedules are outside this feature.

Near the core, stable exponential differences and a separate log(x)
preserve finite logarithmic energies even when x is subnormal or rounds
to zero. At large x, logarithmic products retain small energy/force tails,
including a large epsilon multiplying an underflowing exponential.
Active pairs require positive separation. Zero epsilon bypasses unused
geometry.

## Harmonic repulsion

```text
U = stiffness*(cutoff-r)^2, r < cutoff
U = 0,                    r >= cutoff
```

Constructor/source order is stiffness, cutoff. Stiffness is nonnegative
and absorbs the usual factor of one half. This is source `harmonic/cut`;
it is a pair interaction, distinct from bonded harmonic stretching.
Both energy and force vanish at the cutoff. An active overlap has a
radial cusp and fails explicitly; zero stiffness gives zero interaction.

## Typed mixing and source imports

Start with the [Born/Gaussian](../examples/born-gaussian.json),
[Pedone](../examples/pedone.json),
[Uhlenbeck-Ford](../examples/uhlenbeck-ford.json) or
[harmonic repulsion](../examples/harmonic-repulsion.json) example.
Standalone JSON keys accept the constructor fields above. Typed explicit
children use `RadialMixture` / `radial_mixture`. Source coefficient import
uses `lammps_coefficients:"born/gauss"`, `"pedone"`, `"ufm"` or
`"harmonic/cut"`. Both Pair Coeffs and PairIJ Coeffs are supported.

Born/Gaussian and Pedone require explicit coefficients for every evaluated
type pair, with optional per-pair cutoffs. Uhlenbeck-Ford and harmonic
repulsion mix missing unlike pairs from their like coefficients using
`mixing:"geometric"` (default), `"arithmetic"` or `"sixthpower"` on the
imported radial mixture. Explicit unlike rows take precedence. UFM mixes
sigma and cutoff as distances; harmonic repulsion uses cutoff as the
length for both energy and distance mixing. Sixth-power energy mixing
includes `2*wi^3*wj^3/(wi^6+wj^6)` multiplying the geometric strength.

Python callers can construct the same explicit tables with
`UhlenbeckFord.mixture` or `HarmonicRepulsion.mixture`:

```python
from matterweave import UhlenbeckFord, HarmonicRepulsion

fluid = UhlenbeckFord.mixture(
    ((1, 1, .3, .9, 3.), (2, 2, .18, 1.08, 2.7)),
    mixing='arithmetic',
)
harmonic = HarmonicRepulsion.mixture(
    ((1, 1, .2, 3.), (2, 2, .12, 2.7)),
    mixing='sixthpower',
)
```

UFM rows contain type1, type2, epsilon, sigma and optional cutoff;
omitted cutoffs use the method's cutoff argument (default 3). Harmonic
rows contain type1, type2, stiffness and cutoff. Every present type needs
its like coefficient. The returned RadialMixture embeds the completed
pair table for serialization and continuation.

## Cutoffs, images and dynamics

Native cutoff modes are `none`, `energy_shift` and `force_shift`.
Each typed pair retains its own cutoff and shift. All four laws use the
LJ channel of `SpecialBonds`, including fractional weights. `PeriodicImages`
adds complete finite image sums and self-image cell work; image-specific
molecular weights are available through `ImageSpecialBonds`.

Parameters normalize numeric scalar inputs, including NumPy scalars.
Forces and full cell virials differentiate reported native energies.
Point/sphere/body NVE, NVT, NPT and Langevin integration supports exact
native continuation. Checkpoints embed all coefficients, so imported
protocols continue after the original files are deleted. Source accelerator
implementations, adaptive parameter schedules and tail corrections are
outside these native laws.

## Source differences and validation

The pinned source Born/Gaussian coefficient reader accepts an optional
cutoff but checks an unreachable argument count before applying it.
Native honors that coefficient. Matched comparisons use a common global
cutoff. A separate audit with pair cutoff 1.5, global cutoff 3 and r=2
finds native energy/force zero; source energy `-.02566644975` and force
`-.17448274769` agree with the untruncated equation within `2.78e-17`.
OPENMP inherits the same coefficient reader; KOKKOS also uses the base
coefficient reader and initialization.

Source Pedone's energy-shift offset subtracts the repulsion in the cutoff
energy instead of adding it. Native subtracts the actual complete energy
at cutoff. A separate audit predicts the source-minus-native difference
`2*repulsion/cutoff^12 = 6.96452778849e-8`, matching within `6.24e-17`;
forces agree. Matched shifted Pedone controls set repulsion to zero.
OPENMP and KOKKOS inherit the base offset calculation.

Two UFM audits retain the source's direct-subtraction limits. At r=1e-9,
source energy/force are infinite while native gives energy `9.62470417435`
and force `464758001.545`, agreeing with independent calculus within
`1.34e-15` relatively. At r=6.5 the source energy rounds to zero while
native retains `3.08095019529e-20`; both forces agree with the derivative.
Nonfinite source values are strings in valid JSON; raw dumps are retained.

The [benchmark](../benchmarks/fluid_radial.py) and
[archive](../benchmarks/results/fluid-radial/README.md) retain 121 matched
cases, 769 frames and 198 exact continuations. Matched profiles include
signed Born/Gaussian strengths, a smooth centered Gaussian, Pedone with
and without an inverse-power core, two UFM widths, unequal typed
parameters, all three mixing rules, fractional weights, cutoffs/shifts,
NVE/NVT/NPT and primitive image cells. No source energy, force or pressure
correction is applied. Maximum energy and force differences are `4.45e-15`
and `5.13e-15`. Additional native controls cover 144 particle/bath/mode
combinations with exact restart. Twelve NVE refinement series have drift
ratios between `3.9848` and `4.0001`. The 158 independent 120-digit controls cover
ordinary laws, subnormal cores, scaled far tails and unit-scale changes;
maximum relative error is `1.97e-13`. Tests verify Cartesian
gradients, all nine affine cell changes, imports, NumPy scalar parameters,
JSON forms and continued protocols.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
manuals for [Born/Gaussian](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_born_gauss.rst),
[Pedone](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_pedone.rst), [UFM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_ufm.rst)
and [harmonic/cut](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_harmonic_cut.rst), with corresponding
[Born/Gaussian](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_born_gauss.cpp),
[Pedone](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_pedone.cpp),
[UFM](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_ufm.cpp) and
[harmonic/cut](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_harmonic_cut.cpp) implementations.
Matching accelerator expressions were inspected; numerical comparisons
use serial base styles with Verlet integration. Source files are unchanged.
