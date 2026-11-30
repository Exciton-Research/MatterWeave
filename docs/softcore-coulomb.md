# Soft-core Coulomb interactions

`SoftCoreCoulomb` implements the Beutler `coul/cut/soft` law using current
particle charges. Activation zero removes the interaction; positive softness
keeps a finite core until activation reaches one.

```python
from matterweave import SoftCoreCoulomb

pair = SoftCoreCoulomb(activation=.3, exponent=2., softness=2.,
                       dielectric=1.7, cutoff=3.5)
energy, force = pair.pair_values(1.2, .4, -.3)
derivative = pair.activation_derivative(1.2, first_charge=.4,
                                         second_charge=-.3)
```

With `l = activation`, `n = exponent`, `a = softness`, and
`Q = coupling*qi*qj/dielectric`, the unshifted law is

```text
D = a*(1-l)^2 + r^2
U = Q*l^n/sqrt(D)
F = Q*l^n*r/D^(3/2)
```

`F` is positive for repulsion and negative for attraction. Softness has
length-squared units. Activation lies in `[0,1]`; exponent and dielectric
are positive; softness and coupling are nonnegative. Coupling defaults to
one for consistent reduced units; other unit conventions require an
explicit Coulomb conversion factor. Units are not inferred or converted.

`radial(r)` uses unit charges. `pair_values` uses the two supplied charges;
normal state evaluation uses each owner's current charge. Their product,
dielectric, molecular weight and kernel are contracted without prematurely
rounding dimensional factors. All methods reject nonrepresentable final
radial energies, forces or derivatives. Neighbors use unsquared physical
distances, preserving small separations and large charge/denominator ranges.

The analytic `activation_derivative` differentiates raw radial energy before
cutoff shifts. At activation zero it is zero for `n > 1`, equals the
unscaled kernel for `n == 1`, and diverges for `0 < n < 1` with nonzero
charge product. Singular active cores fail. At a finite soft overlap the
force is zero. Zero activation, coupling, or either zero charge gives zero
energy and force, including overlap. A zero charge product also has zero
activation derivative under this fixed-charge convention.

`cutoff_mode='none'` matches source `coul/cut/soft`. Native `energy_shift`
and `force_shift` add conservative cutoff options. Source does not shift
this Coulomb energy. Force shifting can introduce a directional cusp at
coincidence and is rejected when that force is nonzero. No reciprocal-space
term, neutralizing background or tail correction is included. This is a
finite-cutoff Coulomb model; Ewald/PPPM soft-core forms are separate models.

`RadialMixture` accepts explicit typed soft-core Coulomb children, including
per-pair activations. Every present type pair is required; cross-activation
mixing and source FEP coefficient import are not inferred. Coulomb weights
from `SpecialBonds` apply independently of LJ weights. Zero-weight pairs are
skipped before singular core evaluation. `PeriodicImages` includes all
finite-cutoff lattice images and half self images; `ImageSpecialBonds`
provides physical image exclusions. Ordinary image range restrictions
apply. Owner and neighbor limits default to one million.

The model composes with [soft-core LJ](softcore-lj.md), including distinct
LJ/Coulomb molecular weights. Run files use `style: "softcore_coulomb"`,
the constructor fields, and explicit top-level charges or imported physical
charges. Both potential-list and potential-mapping forms work. Checkpoints
retain charges, current cell, forces, complete translational/rotational
phase, bath state and protocol progress. Examples are
[point particles](../examples/softcore_coulomb.json) and
[oriented bodies](../examples/softcore_coulomb_body.json).

## Source references and validation

The reference is revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP soft-potential manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [pair_coul_cut_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_coul_cut_soft.cpp).
The implementation was checked against the manual equation and source
charge ordering, dielectric, activation exponent and special-Coulomb weights.

Source forms the cube of its softened denominator directly. That cube
can underflow or overflow while the physical force remains finite. Source
also produces undefined values for unsoftened deactivated or zero-charge
overlaps. Actual source audits distinguish those cases from ordinary
agreement controls. Native retains finite dimensional kernels and the
stated inactive-pair limit. Source files and executables remain unchanged.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_coulomb \
  --lmp build/reference-fep/lmp --out /tmp/softcore-coulomb-results
```

The [completed benchmark](../benchmarks/results/softcore-coulomb/README.md)
retains uniform/typed charged trajectories, separate molecular weights,
combined LJ/Coulomb controls, tilted cells, primitive image sums versus
source supercells, independent high-precision kernels/derivatives and exact
continuations. Unit finite differences independently check Cartesian
forces and all nine affine cell-work derivatives.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
