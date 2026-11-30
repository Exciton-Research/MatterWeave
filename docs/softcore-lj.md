# Soft-core Lennard-Jones interactions

`SoftCoreLennardJones` provides the Beutler 12-6 potential used by source
`lj/cut/soft`. The activation parameter smoothly creates or removes a pair
interaction while retaining a finite core when `softness > 0` and
`activation < 1`.

```python
from matterweave import SoftCoreLennardJones

pair = SoftCoreLennardJones(epsilon=.2, sigma=1.1, activation=.3,
                            exponent=2., softness=.5, cutoff=3.5)
energy, radial_force = pair.radial(1.2)
d_energy_d_activation = pair.activation_derivative(1.2)
```

Write `l` for activation, `n` for exponent, and `a` for softness. Then

```text
D = a*(1-l)^2 + (r/sigma)^6
U = 4*epsilon*l^n*(1-D)/D^2
F = 24*epsilon*l^n*(r/sigma)^6*(2-D)/(r*D^3)
```

`F` is positive for repulsion. `epsilon >= 0`, `sigma > 0`, `n > 0`,
`a >= 0` and `0 <= l <= 1` are required. Activation zero disables energy
and force, including coincident centers. At activation one the ordinary
Lennard-Jones law is recovered. At a finite soft core, coincident centers
have finite energy and zero force. An active unsoftened core at coincidence
is singular and fails explicitly.

`activation_derivative(r)` differentiates the raw radial energy before
cutoff shifts. At activation zero the derivative is zero for `n > 1`,
equals the unswitched radial prefactor for `n == 1`, and generally diverges
for `0 < n < 1`. A vanishing prefactor has a zero endpoint derivative.
The method rejects divergent endpoints and singular cores. This derivative
does not implicitly sum a configuration or differentiate cutoff shifts.

`cutoff_mode` accepts `none`, `energy_shift`, and `force_shift`. The first
two match source `pair_modify shift no/yes`; force shifting is an additional
native conservative option. A force shift can create a directional cusp at
an otherwise finite coincident core and is rejected there if its force is
nonzero. No tail correction is included.

`RadialMixture` accepts explicit `(type1, type2, pair)` rows containing
soft-core models, allowing independent activation, energy, length and cutoff
parameters for each type pair. Every present type pair must be supplied.
There is no implicit cross-activation mixing or automatic interpretation of
source FEP coefficient sections. `SpecialBonds` uses LJ molecular weights;
zero-weight pairs are skipped before core evaluation. `PeriodicImages`
provides complete finite-cutoff lattice sums, including self images, and
`ImageSpecialBonds` supplies physical molecular-image exclusions.

The implementation retains exact rational core differences and dimensional
contractions, with a 120-digit activation power. Small `1-D` and `2-D`
residuals remain available even when their denominators round to one or
two. Finite energies and forces survive unrepresentable intermediate
powers, squared distances and normalized weights. Final values outside the
finite range fail. Primary neighbor observation shares the bounded
`ZeroPair` geometry; image enumeration retains the common image-cutoff and
`max_images` restrictions. `max_atoms` and `max_pairs` default to one million.
These are standard-library reference calculations.

Run files use `style: "softcore_lj"` with the constructor fields. Both
potential-list and potential-mapping forms work. All parameters and random,
rotational, pressure and protocol phases are retained in checkpoints.
Examples are [point particles](../examples/softcore_lj.json) and
[oriented bodies](../examples/softcore_lj_body.json).

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP soft-potential manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [pair_lj_cut_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_cut_soft.cpp).
The implemented style is the Beutler 12-6 form. Gapsys, 9-6, Coulomb,
TIP4P and Morse soft-core forms are separate models.

The source implementation directly forms sigma's sixth power, squared
distances and `1-l`. Native retains finite results when those intermediates
underflow or lose a significant activation increment. Source also produces
undefined values at a zero-activation, zero-softness overlap; native uses
the deactivated zero interaction. Actual source audits are separate from
ordinary agreement gates. Primitive-cell comparisons avoid placing a
lattice translation exactly on a discontinuous hard cutoff.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_lj --lmp build/reference-fep/lmp \
  --out /tmp/softcore-lj-results
```

The [saved benchmark](../benchmarks/results/softcore-lj/README.md) includes
uniform and typed source trajectories, primitive-cell/supercell comparisons,
independent energy/force/activation derivatives, finite-range audits,
ensembles and exact continuations. Cartesian and affine finite differences
independently verify conservative forces and pressure work.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
