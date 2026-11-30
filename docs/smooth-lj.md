# Lennard-Jones with a smoothed radial force

`SmoothLennardJones` / `smooth_lj` implements the pinned LAMMPS `lj/smooth`
force law. `SmoothLennardJonesMixture` / `smooth_lj_mixture` adds typed
coefficients, all three LJ mixing rules and explicit cross-pair overrides.
Both run in the Python and NumPy engines, accept molecular weights and
support complete [periodic image sums](periodic-images.md).

Below `inner=a` the potential is ordinary LJ,
`U=4*epsilon*((sigma/r)^12-(sigma/r)^6)`. Between `a` and `cutoff=b`,
its radial force is the unique cubic matching LJ force and force derivative
at `a`, with zero force and derivative at `b`. Define
`d=b-a`, `F0=F_LJ(a)`, `G0=F_LJ'(a)`, `t=(b-r)/d`. Then

```text
F(r) = t^2 * ((3*F0+d*G0) - (2*F0+d*G0)*t)
I(r) = (b-r)*t^2 * ((3*F0+d*G0)/3 - (2*F0+d*G0)*t/4)
I(a) = d*(F0/2+d*G0/12)
edge = U_LJ(a)-I(a)
```

`I(r)` is the integral of force from `r` to `b`. With
`cutoff_mode="none"` (default), the tail energy is `edge+I(r)` and the
core is unchanged. This preserves the source's default energy, including
its jump to zero when a pair exits the cutoff. `energy_shift` uses `I(r)`
in the tail and `U_LJ(r)-edge` in the core, giving continuous energy, force
and force derivative. `force_shift` is identical for a nonzero smoothing
interval because the cutoff force is already zero. A cubic continuation can
change force sign within the smoothing interval; the native model preserves
that source behavior.

Shifted energies are evaluated directly from the force integral rather
than subtracting nearly equal endpoint constants. A second polynomial
anchored at the inner join preserves zero/small core energies and the
joining force. Nearby core differences use `expm1` and `log1p`. Thus the
outer energy and force retain their cubic and quadratic zero, respectively,
down to the nearest representable interior distance.

Parameters require finite `epsilon>=0`, `sigma>0`, and `0<inner<=cutoff`.
Zero amplitude disables the term, including overlap. Otherwise overlap
fails. Equal inner/outer cutoffs are the source's sharp LJ special case;
energy shift gives ordinary shifted LJ. Native `force_shift` additionally
subtracts that sharp cutoff force, an explicit native extension for this
special case. No tail correction is inferred.

## Typed coefficients and import

```python
from matterweave import SmoothLennardJonesMixture
pair = SmoothLennardJonesMixture(
    ((1, 1, .4, .9, 1.4, 2.8), (2, 2, .7, 1.1, 1.7, 3.2)),
    mix='sixthpower', cutoff_mode='energy_shift')
```

Each row is `(type1,type2,epsilon,sigma,inner,cutoff)`. Every declared type
needs a diagonal row. Missing cross pairs use geometric, arithmetic or
sixth-power mixing. Epsilon uses the source LJ energy rule, including
sigma-dependent sixth-power weighting. Sigma and both cutoffs use the
selected distance rule. Explicit cross rows override mixing. Duplicate
pairs and undeclared diagonals fail. Coefficients retain the input unit
system; no time, energy or distance conversion is applied.

`LammpsData.pair_coefficients('lj/smooth', cutoff=..., inner=...)` reads
diagonal or PairIJ source coefficients. Source rows contain epsilon/sigma
and optionally both cutoffs. Rows without cutoffs require both global
fallbacks. Run files use the same conversion:

```json
"potentials": {
  "smooth_lj_mixture": {
    "lammps_coefficients": "lj/smooth",
    "inner": 1.4, "cutoff": 3.2,
    "mix": "geometric", "cutoff_mode": "energy_shift"
  }
}
```

The global fallbacks are omitted when every source row includes cutoffs.
See the [typed import example](../examples/smooth-lj.json) and
[uniform pair example](../examples/smooth-lj-pair.json). Molecular exclusions
use LJ weights on the complete smoothed term. `RadialMixture` accepts a
uniform child with its selected cutoff convention; mixed tables own their
search and molecular weights. `PeriodicImages` accepts either uniform or
typed models and uses image-resolved molecular exclusions as documented.
Native checkpoints embed the complete coefficients and cutoff convention.

## Validation

The [benchmark](../benchmarks/smooth_lj.py) and
[archived results](../benchmarks/results/smooth-lj/README.md) retain 112
matched source controls and 472 frames. Cases cover five radial profiles,
inner/cutoff edges, a narrow switch, a zero-energy inner join, raw/shifted
energies, all mixing rules, cross overrides, molecular weights, cutoff
crossings, NVE/NVT/NPT and primitive self-images. Fifty-six independent
100-digit polynomial integrals check the full radial law. Twelve further
native point/sphere/body controls include Langevin and exact continuation.
Forty-two continuations are exact, and NVE energy error decreases by four
under timestep halving. Tests add all Cartesian force derivatives, all nine
affine cell derivatives, self-image work, equal-cutoff limits, imported
global cutoffs, and file-independent protocol continuation in both JSON forms.

The consulted [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_smooth.rst)
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_smooth.cpp)
are pinned to revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The native formulas preserve the source model with more accurate endpoint
evaluation. At the nearest point inside one attractive-profile cutoff,
source shifted energy rounds to zero and force to `2.22e-16`; native
energy `1.87e-47` and force `1.26e-31` match the independent integral.
