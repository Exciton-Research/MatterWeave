# Soft-core class-2 Lennard-Jones interactions

`SoftCoreClass2LennardJones` implements the Beutler `lj/class2/soft` 9-6
law. It shares activation, cutoff, molecular-weight and neighbor controls
with [soft-core 12-6 LJ](softcore-lj.md), using the class-2 well convention.

```python
from matterweave import SoftCoreClass2LennardJones

pair = SoftCoreClass2LennardJones(epsilon=.2, sigma=1.1, activation=.3,
                                  exponent=2., softness=.5, cutoff=3.5)
energy, force = pair.radial(1.2)
derivative = pair.activation_derivative(1.2)
```

For activation `l`, exponent `n`, and softness `a`,

```text
D = a*(1-l)^2 + (r/sigma)^6
U = epsilon*l^n*(2/D^(3/2) - 3/D)
F = 18*epsilon*l^n*(r/sigma)^6*(D^(-5/2) - D^(-2))/r
```

At full activation, the minimum is at `r=sigma`, with energy `-epsilon`.
Sigma uses the class-2 minimum-distance convention. Epsilon is nonnegative;
sigma and exponent are positive; softness is nonnegative; activation lies
in `[0,1]`. Zero activation or epsilon disables energy and force, including
overlap. A positive softened denominator has zero force at coincidence.
Active unsoftened overlaps are singular and fail explicitly.

`activation_derivative` differentiates the raw radial energy before cutoff
shifts. The derivative is zero at activation zero for `n > 1`, equals the
unscaled radial kernel for `n == 1`, and generally diverges for `n < 1`.
Singular families and nonrepresentable final radial results fail. Neither
configuration sums nor derivatives of cutoff shifts are inferred.

`cutoff_mode='none'` and `energy_shift` match source unshifted/shifted
energies. Native also provides conservative `force_shift`. A nonzero shifted
force is undefined at coincidence and is rejected there. No tail correction
is included. Source `pair_coeff` import and implicit cross-activation mixing
are not supplied; `RadialMixture` accepts complete explicit typed rows.

`SpecialBonds` applies LJ weights; zero-weight pairs are skipped before core
evaluation. `PeriodicImages` sums complete finite-cutoff images and half
self images. `ImageSpecialBonds` provides physical image exclusions. Owner
and neighbor limits default to one million; image enumeration retains the
shared image-range restrictions. Point, sphere and oriented-body dynamics,
thermostats, pressure control and staged runs retain exact continuation.

The energy, force and activation derivative each have a cancellation-prone
numerator. Native rationalizes them before rounding, retaining exact
rational differences such as `1-D` and `4-9*D`, followed by a 120-digit
square root and activation power. The activation derivative also uses a
rationalized combined numerator. Finite dimensional values survive lost
intermediate powers and very small residuals near stationary points.

Run files use `style: "softcore_class2"` with the constructor fields and
either potential-list or potential-mapping syntax. Examples are
[point particles](../examples/softcore_class2.json) and
[oriented bodies](../examples/softcore_class2_body.json).

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [soft-potential manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst),
the [class-2 convention](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_class2.rst),
and [pair_lj_class2_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_class2_soft.cpp).

Source directly forms sigma's sixth power and subtracts its energy terms.
Actual audits distinguish underflowing powers, deactivated singular cores
and cancellation near zero energy. Ordinary agreement controls avoid those
ill-conditioned source cases and hard-cutoff surfaces. Independent
2,000-digit checks cover near-zero energy, force and activation derivative.
Source files and reference executables remain unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_class2 \
  --lmp build/reference-fep/lmp --out /tmp/softcore-class2-results
```

The [saved benchmark](../benchmarks/results/softcore-class2/README.md) retains
uniform/typed source trajectories, molecular weights, tilted cells,
primitive image sums, independent kernels/derivatives and complete physical
continuations. Cartesian and affine finite differences independently check
forces and pressure work.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
