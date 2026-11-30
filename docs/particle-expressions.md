# Pair formulas with particle charges and radii

`ChargeExpressionPair` / `charge_expression_pair` and `SphereExpressionPair` /
`sphere_expression_pair` extend [custom pair energies](pair-expressions.md)
with current particle properties. They support analytic forces, full cell
work, explicit typed tables, image sums, source coefficient import and
embedded checkpoint continuation. The [complete example](../examples/particle-expressions.json)
combines ordinary, charge-dependent and radius-dependent children.

```python
from matterweave import ChargeExpressionPair, SphereExpressionPair

charge = ChargeExpressionPair("qi*qj*exp(-.4*r)/r+.3*exp(-r)",
                              cutoff=3.2, dielectric=2.)
sphere = SphereExpressionPair(".4*(r-radi-radj)^2+.1*radi*radj/r",
                              cutoff=3.2, cutoff_mode="force_shift")
```

Both use the existing [mathematical expression syntax](expression-walls.md),
including semicolon definitions, named parameters and the native `rc`
cutoff variable. Reserved particle inputs cannot be redefined. Expressions
are parsed as mathematics and do not execute Python code.
[Screened nuclear `zbl()` formulas](zbl-expressions.md) are also available
with explicit unit scaling. Runtime LAMMPS variable substitution is not
implemented.

## Units and current properties

The charge formula receives `qi=q[i]/sqrt(dielectric)` and
`qj=q[j]/sqrt(dielectric)`. The dielectric must be finite and positive;
the default is one. Thus `qi*qj/r` gives `q[i]*q[j]/(dielectric*r)`.
An independent term such as `.3*exp(-r)` is unaffected by the dielectric.
This follows source `lepton/coul`, which scales each charge by
`sqrt(C/dielectric)`, with `C` its unit-system Coulomb conversion factor.
MatterWeave uses `C=1`; to translate a source system with another `C`,
multiply its stored charges by `sqrt(C)` and supply matching energy,
length, mass and time units. Constants in the formula must have the
corresponding units.

The sphere formula receives `radi=state.radii[i]` and
`radj=state.radii[j]`. These are actual current spherical radii, including
radius changes prepared by plastic contacts. Radii are held fixed when
differentiating center distance and affine cell work. Point and ellipsoid
states without explicit spherical radii are rejected; no radius is inferred
from particle type or ellipsoid axes.

Inputs are read anew for every pair evaluation. Changed charges or radii
also change any cutoff shift. There is no stale per-type property cache.
Use formulas symmetric under exchanging the two particle inputs for
storage-order-independent physics. Like source Lepton, the model supplies
the current neighbor's `i` and `j`; it does not average asymmetric formulas.

## Weights, shifts and composition

Charge expressions multiply their complete formula by molecular
`special_bonds.coul` weights. Sphere expressions use `special_bonds.lj`.
This includes any charge-independent term inside a charge expression.
`RadialMixture` may combine both variants with ordinary radial children;
each child selects its own weight family. Set topology and search on
the outer table and specify every type pair explicitly.

`cutoff_mode` accepts `none`, `energy_shift` and `force_shift` with the
same [domain and overlap rules](pair-expressions.md#cutoffs-domains-and-weights)
as ordinary expressions. Shifts are evaluated using each pair's current
properties. Source `lepton/coul` and `lepton/sphere` reject
`pair_modify shift`; both native shift modes are deliberate extensions.
`PeriodicImages` includes self images and complete cell work, with
image-resolved LJ/Coulomb exclusions selected by the wrapped variant.

Charge expressions add exactly the specified finite-cutoff pair energy.
They add no self energy, background, reciprocal term or bare exclusion
correction. Source compatibility flags for Ewald/PPPM/MSM do not define
a native long-range splitting of arbitrary formulas. Use dedicated
electrostatic models when that functionality is required. Charge-expression
children advertise their charge dependence, so charge-equilibration models
reject them as companions that would change the charge minimum.

## Import and continuation

`LammpsData.radial_pairs("lepton/coul", dielectric=..., cutoff=...,
cutoff_mode=...)` and `radial_pairs("lepton/sphere", ...)` read quoted
`Pair Coeffs` and `PairIJ Coeffs`. A row without its own cutoff needs a
positive fallback. The dielectric is an external source setting, not a
coefficient, and is accepted only for charge-expression imports.

In a JSON run with an imported system, select `radial_mixture` and
`lammps_coefficients="lepton/coul"` or `"lepton/sphere"`. Optional
`dielectric` applies to all imported charge children. Coefficients,
formulas, parameters, exclusions and all bath/protocol phase are embedded
in checkpoints; the original input files can be removed after loading.

Charge expressions support point, sphere and ellipsoid dynamics. Sphere
expressions require sphere dynamics. Both support NVE, NVT, NPT and
Langevin baths. Scalar evaluation uses only the standard library; array
dynamics and checkpoints require NumPy.

## Validation and references

The [reproducible benchmark](../benchmarks/particle_expressions.py) retains
34 unchanged source controls, 546 source frames and 52 exact continuations.
Controls cover uniform/typed formulas, two dielectrics, different LJ/Coulomb
molecular weights, NVE/NVT/NPT including `nvt/sphere` and `npt/sphere`,
tilted cells and primitive cells against 64 explicit source particles.
Maximum force and energy differences are `3.89e-15` and `5.33e-15`.
Thirty-six independent pair checks agree within `5.56e-17`; conservative
NVE refinement ratios lie between `3.99931` and `4.00010`.
Tests also check Cartesian/nine affine derivatives, changed properties,
particle permutations, growing plastic-contact radii, mixed weight families,
image exclusions, quoted imports and deleted-file protocol continuation.
[Results and portable decks](../benchmarks/results/particle-expressions/README.md).

Consulted the [Lepton pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_lepton.rst),
[`PairLeptonCoul`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/LEPTON/pair_lepton_coul.cpp),
[`PairLeptonSphere`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/LEPTON/pair_lepton_sphere.cpp)
and charge conversion in [`Force::init`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/force.cpp)
at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
No LAMMPS source is changed.
