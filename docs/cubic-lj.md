# Cubic Lennard-Jones continuation

`CubicLennardJones` / `cubic_lj` and `CubicLennardJonesMixture` /
`cubic_lj_mixture` implement source `lj/cubic`: an ordinary LJ core joined
at its inflection point to a cubic attractive tail. Energy, force and
curvature match at the splice. Energy and force reach zero at the cutoff;
the curvature generally jumps there. The [example](../examples/cubic-lj.json)
contains typed coefficients, sixth-power mixing and an explicit cross row.

```python
from matterweave import CubicLennardJones

pair = CubicLennardJones(epsilon=.4, sigma=.9)
```

## Fixed geometry and stable endpoint

The splice radius is `rs=sigma*(26/7)^(1/6)`, and `rc=rs*67/48`.
There is no independent user cutoff. Inside `rs`, energy and radial force
are ordinary 12/6 LJ. Outside `rs`, define `d=rc-rs`, `q=rc-r` and
`D=dE_LJ/dr` evaluated at `rs`. The cubic is

```text
E = -D*q^2/d * (1-q/(3*d))
F = -D*(q/d)*(2-q/d)
```

This factorization gives exact zero energy/force at `rc` and avoids
cancellation near its double energy root. At and beyond cutoff, both are
zero. The inner/cutoff radii use the pinned source constants scaled by
`rmin=sigma*2^(1/6)`. The outer slope comes from the LJ core at the splice.
Its rounded constants and the source cubic differ only at floating-point
roundoff. Raw source endpoint values are retained in the benchmark.

For `epsilon=.4, sigma=.9`, the nearest representable distance below
cutoff has native energy `-1.18448e-31`, while the source expanded
polynomial gives `-2.22045e-17`. Both return exactly zero at cutoff.
This is cancellation in the source endpoint expression; no source
coefficients or source code are changed.

`epsilon` must be finite and nonnegative; `sigma` must be finite and
positive. Included zero-distance cores are rejected. Zero epsilon disables
the pair, including at overlap. `cutoff_mode` accepts `none`, `energy_shift`
and `force_shift`; all are equivalent because cutoff energy/force are
already exactly zero. The source shift option is unnecessary and is not
used by reference controls. No tail correction is added.

## Type mixing, topology and import

Mixture rows are `[type1,type2,epsilon,sigma]`. Each declared type requires
a diagonal row. Explicit cross rows override mixing. Geometric/arithmetic
rules use the geometric epsilon mean and the selected sigma mean.
Sixth-power mixing uses the sixth-power distance mean and the ordinary
LJ energy factor `2*sigma1^3*sigma2^3/(sigma1^6+sigma2^6)`. Logarithmic
evaluation retains finite mixed amplitudes when the width ratio is tiny.
Every pair's splice and cutoff follow its resulting sigma.

Set `search` and molecular `special_bonds.lj` weights on the mixture.
Weights multiply the complete energy and force. `RadialMixture` accepts
uniform cubic children. `PeriodicImages` supports both forms, including
self-image work and translated `ImageSpecialBonds` exclusions.

`LammpsData.pair_coefficients("lj/cubic")` reads diagonal or PairIJ source
rows. Imported JSON systems select `cubic_lj_mixture` with
`lammps_coefficients="lj/cubic"`. Explicit/fallback independent cutoffs
are rejected. Loaded coefficients, mixing, topology and protocol/bath
phase are embedded in checkpoints; source data and run files can be deleted.

Scalar evaluation uses the standard library. NumPy dynamics support NVE,
NVT, NPT and Langevin baths, including sphere and oriented-body rotations,
with exact continuation.

## Validation and references

The [benchmark](../benchmarks/cubic_lj.py) retains 33 source controls,
385 source frames and 34 exact continuations. Controls cover all three
mixing rules, diagonal/explicit unlike coefficients, fractional molecular
weights, uniform pairs, NVE/NVT/NPT, both splice sides, exact/near cutoff,
a cutoff-crossing trajectory and primitive self/typed image cells against
explicit source supercells. Maximum force and energy differences are
`4.27e-14` and `7.11e-15`; maximum pressure difference is `2.56e-15`.

Twenty-four independent 80-digit polynomial evaluations agree within
`3.08e-15` scaled error. NVE refinement ratios are `4.0001713` and
`4.0000426`. All 22 source trajectories and 12 additional native controls
continue exactly; native controls include nonzero sphere/body rotations
under four baths. Tests additionally check all Cartesian/nine affine
derivatives, continuity, endpoint stability, mixing extremes, type
permutations, source imports and deleted-file staged protocols.
[Measurements and portable decks](../benchmarks/results/cubic-lj/README.md).

Consulted the [lj/cubic manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lj_cubic.rst),
[`PairLJCubic`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_cubic.cpp)
and its [dimensionless constants](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-PAIR/pair_lj_cubic_const.h)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`. The underlying
potential is Holian and Ravelo, Physical Review B 51, 11275 (1995).
