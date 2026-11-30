# Periodic, shifted and restricted bending

Four typed angle models add periodic coordination angles, shifted cosine
wells, exact exponential wells and restricted MARTINI bending. They
provide analytic forces, complete cell work, imported coefficients and
exact continuation. The [complete example](../examples/bending-extensions.json)
combines all four on a synthetic three-particle system, not a material fit.

Every `angles` row is `[i,j,k,type]`, with vertex `j`. Coefficient rows
start with a positive type label. Native targets are radians in `[0,pi]`.
Finite signed amplitudes are supported; positive amplitudes give the usual
wells. End-atom reversal preserves each angle.

| Class / run-file style | Coefficients after `type` | Energy |
| --- | --- | --- |
| `CosinePeriodicAngles` / `cosine_periodic_angles` | `C,B,n` | `2*C/n**2*(1-B*(-1)**n*cos(n*theta))` |
| `CosineShiftAngles` / `cosine_shift_angles` | `Umin,theta0` | `-Umin/2*(1+cos(theta-theta0))` |
| `CosineShiftExpAngles` / `cosine_shift_exp_angles` | `Umin,theta0,a` | `-Umin*expm1(a*b)/expm1(a)`, `b=(1+cos(theta-theta0))/2` |
| `CosineSquaredRestrictedAngles` / `cosine_squared_restricted_angles` | `K,theta0` | `K*(cos(theta)-cos(theta0))**2/sin(theta)**2` |

```python
from matterweave import CosinePeriodicAngles, CosineShiftExpAngles

coordination = CosinePeriodicAngles(((0,1,2,1),), ((1,.4,-1,3),))
well = CosineShiftExpAngles(((0,1,2,1),), ((1,.4,.8,2.),))
```

## Limits and source conventions

Periodic `B` is integer `-1` or `1`; `n` is a positive integer.
The input amplitude is `C`, including the explicit `2/n**2` factor.
Chebyshev recurrences evaluate energy and its cosine derivative without
dividing by the angle's sine. Straight and folded geometries have
well-defined zero forces. Source controls cover both signs and
multiplicities 1 through 6; native checks also cover 7 and 8. Any positive
multiplicity supported by the recurrence is accepted.

The shifted cosine is the exact zero-shape exponential limit. Positive
`Umin` gives minimum energy `-Umin` at `theta0`. Exponential bending
shares the stable kernel used by [proper torsions](proper-torsions.md),
with `expm1` ratios for small shapes and scaled exponentials for large
positive shapes. Independent 80-digit references cover shapes from
`-1000` to `1000`, including zero and `+/-1e-14`.

The pinned source angle exponential uses a first-order energy expansion
for `abs(a)<.001`, with the consistent derivative of that expansion.
Native uses the exact normalized potential at every shape. The benchmark
retains raw differences and independently calculated energy/force
corrections for that truncation. This source angle branch differs from
the inconsistent small-shape force in the source's proper-torsion style;
the [torsion audit](proper-torsions.md) documents that separate case.
No source code is changed.

Shifted laws with an interior target have an angular cusp for exactly
collinear arms and reject the undefined Cartesian force. Endpoint
targets zero/pi have finite cosine derivatives and zero collinear force.
Zero amplitude gives zero energy and force. All laws require nonzero arms.

Restricted bending has poles at zero/pi for an interior target. Native
rejects those exact poles. For target zero or pi, the corresponding pole
is removable: energy and force are zero there, with a finite cosine
derivative. Half-angle products retain near-collinear resolution even
when the cosine rounds to `+/-1`. A small nonzero target remains a true
pole. Source divides by `1-cos(theta)**2` directly without these limits.

## Import and continuation

Select imported molecular `Angles` with `topology="system"` or selected
topology types. Matching `lammps_coefficients` values are
`"cosine/periodic"`, `"cosine/shift"`, `"cosine/shift/exp"` and
`"cosine/squared/restricted"`. Degrees convert to radians; periodic sign
and multiplicity are validated and converted to integers. Incompatible
selected styles are rejected before a run starts.

Topology, coefficients and bath phase are embedded in checkpoints and
staged protocols. Files can be removed after loading. Point, sphere and
ellipsoid centers support NVE, NVT, NPT and Langevin baths. Scalar
evaluation requires the standard library; array/checkpoint execution
requires NumPy.

## Validation and references

The [benchmark](../benchmarks/angle_extensions.py) retains 104 unchanged
source controls, 488 frames and 72 exact continuations. Twenty independent
manual energy and endpoint-work controls agree within `3.56e-15`.
NVE energy drifts decrease fourfold under timestep halving. Tests also
check Cartesian/all nine affine derivatives, molecular image shifts,
collinear limits, poles, exponential limits, imported coefficients and
deleted-file protocol continuation.
[Measurements and portable decks](../benchmarks/results/bending-extensions/README.md).

Consulted manuals and corresponding `src/EXTRA-MOLECULE/angle_*.cpp`
implementations at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
[periodic](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine_periodic.rst),
[shifted](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine_shift.rst),
[exponential](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine_shift_exp.rst),
and [restricted](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/angle_cosine_squared_restricted.rst).
The inspected [exponential source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/angle_cosine_shift_exp.cpp)
contains the compared small-shape expansion.
