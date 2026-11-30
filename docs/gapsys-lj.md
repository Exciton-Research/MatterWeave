# Gapsys Lennard-Jones smoothing

`GapsysLennardJones` and `GapsysClass2LennardJones` implement source
`lj/cut/soft/gapsys` and `lj/class2/soft/gapsys`. Activation sets the core
radius; activation zero recovers the ordinary potential. Changing activation
alone never removes a site.

```python
from matterweave import GapsysLennardJones

pair = GapsysLennardJones(epsilon=.2, sigma=1.1, activation=.3,
                          smoothing=.85, cutoff=3.5)
energy, force = pair.radial(.7)
derivative = pair.activation_derivative(.7)
radius = pair.inner_radius()
```

For `l=activation`, `a=smoothing`, and `s=sigma`, the outer laws and radii are

```text
12-6: V(r) = 4*epsilon*((s/r)^12 - (s/r)^6)
      R = a*s*(26*l/7)^(1/6)
 9-6: V(r) = epsilon*(2*(s/r)^9 - 3*(s/r)^6)
      R = a*s*(100*l/49)^(1/6)
```

The 9-6 sigma is the ordinary potential's minimum distance. For `r >= R`
the potential is `V(r)`. Below `R` it is the quadratic Taylor continuation

```text
U(r) = V(R) + V'(R)*(r-R) + V''(R)*(r-R)^2/2
F(r) = -V'(R) - V''(R)*(r-R)
dU/dl = V'''(R)*(r-R)^2*R/(12*l)
```

Energy and its first two radial derivatives agree at the boundary.
`activation_derivative` differentiates raw energy at fixed separation before
cutoff shifts. It is zero outside the core, including activation zero at
every positive separation. Epsilon is nonnegative, sigma and smoothing are
strictly positive, and activation lies in `[0,1]`.

The radial force at a smoothed overlap can be finite and nonzero; such a
state fails because the Cartesian force direction is undefined. Zero epsilon
or zero molecular weight is skipped, including at overlap. An unsmoothed
active overlap fails.

`cutoff_mode` accepts `none`, `energy_shift`, and `force_shift`. Native always
truncates at cutoff, including when `R` exceeds it. Energy shifts subtract
the actual smoothed energy at cutoff; force shifts additionally subtract its
tangent. No tail correction is included.

`RadialMixture` accepts explicit typed rows with independent parameters;
source mixing rules and coefficient import are not inferred. `SpecialBonds`
uses LJ weights; Coulomb weights do not affect these models. `PeriodicImages`
includes finite-cutoff translations and half self images; physical molecular
image exclusions use `ImageSpecialBonds`. Owner and pair limits default to
one million. Common periodic image-range restrictions apply.

Exact rational sixth powers select the core boundary. Rationalizing `R-r`
using `R^6-r^6` preserves small activation derivatives. Dimensional powers
and weighted coefficients are combined before conversion, with a 400-digit
core calculation, so finite results survive intermediate underflow and
overflow. Nearly cancelled core energies, forces and activation derivatives
are recomputed with a fresh 2,000-digit radius and polynomial. This retains
exactly stationary forces even when their separate dimensional terms exceed
float range. Nonrepresentable final requested values fail explicitly.

Run-file styles are `gapsys_lj` and `gapsys_class2`, with the constructor
fields above. Both potential-list and potential-mapping forms work.
Checkpoints preserve parameters, cell, forces, pressure, translation,
rotation, bath phase and protocol progress. Examples cover
[12-6 points](../examples/gapsys_lj.json),
[12-6 bodies](../examples/gapsys_lj_body.json),
[9-6 points](../examples/gapsys_class2.json), and
[9-6 bodies](../examples/gapsys_class2_body.json).
With NumPy installed, use [the example script](../examples/gapsys_lj.py) with `--input` and a new
`--out` trajectory path.

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst),
[12-6 implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_cut_soft_gapsys.cpp), and
[9-6 implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_class2_soft_gapsys.cpp).
Both manual laws and source coefficients were checked.

Source checks the inner branch before the cutoff, allowing interactions
beyond cutoff within the neighbor skin if `R` is larger. Its energy shift
always subtracts the ordinary outer law at cutoff, even when cutoff lies
inside the core. Native truncates at cutoff and shifts its actual law.
Source dimensional powers can lose finite small-scale interactions.
Source requires strictly positive epsilon; native also accepts zero to
disable a pair. Separate actual source audits retain the numerical and
cutoff differences. Ordinary matched controls keep the core below cutoff.
Source files and executables are unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.gapsys_lj \
  --lmp build/reference-fep/lmp --out /tmp/gapsys-lj-results
```

The [saved benchmark](../benchmarks/results/gapsys-lj/README.md) covers both
laws, explicit typed pairs, molecular weights, orthogonal and tilted cells,
primitive images versus supercells, independent high-precision laws and
activation derivatives, and complete checkpoint continuations. Cartesian
and affine finite differences verify force and pressure work separately.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
