# Finite Slater Coulomb pairs

`SlaterCoulomb` / `slater_coulomb` implements the fixed-charge finite pair
law of source `coul/slater/cut`, including its regular overlap limit.
Parameters use consistent native length and charge units, with the same
unit Coulomb conversion constant as the other native charge models:

```text
x = r/decay_length
U = qi*qj/(dielectric*r)*(1-(1+x)*exp(-2*x)), r < cutoff
F = qi*qj/(dielectric*r^2)*(1-(1+2*x*(1+x))*exp(-2*x))
U = F = 0,                                 r >= cutoff
```

Constructor order is decay_length, cutoff, dielectric. Defaults are 1,
3.5 and 1. All three are positive. Decay length corresponds to the global
source lambda, while dielectric corresponds to the global source
`dielectric` command. Charges remain state inputs. This is the complete
finite-cutoff pair law; it supplies no reciprocal-space or background
energy. For the long-range model use [SlaterEwald](slater-ewald.md). Its fixed-charge exponential softening follows the source
expression. The density-density integrals in `SlaterQEq` and
`StreitzMintmire` have their own documented charge-energy conventions.

The inspected manual places parentheses differently in its displayed
energy. The equation above follows the serial implementation and its
matching accelerator expressions, and gives the expected Coulomb limit
at large r.

## Finite core and numerical limits

The energy tends to `qi*qj/(dielectric*decay_length)` at zero separation,
and force tends to zero. More explicitly,

```text
U = qi*qj/(dielectric*decay_length)*(1-2*x^2/3+2*x^3/3+...)
F = qi*qj/(dielectric*decay_length^2)*(4*x/3-2*x^2+...)
```

Native uses a convergent core series and stable exponential differences,
avoiding subtraction of nearly equal terms. At overlap it gives the
finite energy, zero Cartesian force and zero pair virial. It also combines
charge magnitudes and length factors in logarithms, retaining finite
results when an unscaled charge product underflows or overflows. Zero
charges bypass unused pair geometry. A very short decay length approaches
the point Coulomb law at positive separation.

Native cutoff modes are `none`, `energy_shift` and `force_shift`. Cutoff
corrections use the actual current particle charges. Energy shifting
preserves the smooth overlap. Force shifting adds a linear radial term,
which produces a cusp at an active overlap; that case fails explicitly.
The source ignores `pair_modify shift` for this law, so both native shift
modes are explicit extensions.

## Typed cutoffs and input files

Start with the [runnable imported example](../examples/slater-coulomb.json).
Standalone JSON `slater_coulomb` accepts the constructor settings,
`cutoff_mode`, `search` and `special_bonds`. Explicit typed children use
`RadialMixture` / `radial_mixture`. Source import on that mixture accepts
`lammps_coefficients:"coul/slater/cut"`, `decay_length`, `dielectric`,
`mixing` and `cutoff_mode`. Decay length and dielectric default to one.

Source Pair Coeffs rows contain one type and its cutoff; PairIJ Coeffs
rows contain two types and their cutoff. Imported data uses explicit
cutoff values. The source's bare `pair_coeff * *` input command does not
need coefficient values, but this data-file importer requires a value
in each coefficient row. Missing unlike cutoffs mix from like cutoffs
using geometric (default), arithmetic or sixth-power distance mixing.
Explicit unlike rows take precedence; all present types need like rows.
Python callers can construct the same complete typed table with:

```python
from matterweave import SlaterCoulomb

potential = SlaterCoulomb.mixture(
    ((1, 1, 3.5), (2, 2, 2.975)),
    decay_length=1., dielectric=2., mixing='arithmetic',
)
```

All molecular weights use the Coulomb channel, including fractional
weights. `PeriodicImages` sums complete finite real-space images and
self-image cell work; image-specific weights use `ImageSpecialBonds`.
Point/sphere/body NVE/NVT/NPT and Langevin support full cell virial and
exact native continuation. Numeric scalar parameters normalize for
calculation and serialization, including NumPy inputs. Checkpoints embed
all imported cutoffs and settings. Staged runs can continue after their
original data/run files are deleted.

## Validation and source limits

The [benchmark](../benchmarks/slater_coulomb.py) and
[archive](../benchmarks/results/slater-coulomb/README.md) retain 67 matched
source cases, 499 frames and 72 exact continuations. Controls include
three decay lengths, two global dielectrics, geometric/arithmetic/
sixth-power cutoff mixing, fractional Coulomb molecular weights,
NVE/NVT/NPT, ignored source energy shifting and primitive self images.
No source correction is applied. Maximum energy and force differences
are `1.05e-16` and `2.85e-16`.

Eighty-three independent 110-digit energy/derivative controls include
zero distance, tiny cores, point limits and extreme charge products;
maximum relative error is `1.91e-13`. Tests check Cartesian gradients,
all nine affine cell changes, source mixing/imports, NumPy scalar inputs,
both JSON forms and continued protocols. Thirty-six additional native
particle/bath/mode controls all resume exactly. Three NVE refinement
series give energy-drift ratios `3.99995` to `4.00003`.

Three separate source audits retain numerical limits. At overlapping
charges .2 and -.2, source energy/force are NaN while native energy is
`-.04` and force zero. At r=1e-9, source energy is `-.0399999944278` and
force zero; native energy is `-.04` and force `-5.33333332533e-11`, matching
independent calculus within `2.67e-15` relatively. With charges of magnitude
1e-200 and distance/decay length 1e-100, source's charge product vanishes.
Native retains energy `-7.29329433527e-301` and force
`-3.23323583817e-201`, agreeing with independent calculus within
`1.16e-13` relatively. Nonfinite source values are strings in valid JSON;
raw dumps and decks are retained separately from matched controls.

References: LAMMPS revision `06428256f980b63d014d81b9ad973a6141976a1b`,
[manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul_slater.rst),
[serial pair law](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_coul_slater_cut.cpp), and
[inherited cutoff coefficients/mixing](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_coul_cut.cpp).
Matching accelerator expressions were inspected; numerical comparisons
use the serial base style with Verlet integration. Source files are unchanged.
