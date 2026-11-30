# CHARMM energy-switched soft-core LJ

`SoftCoreCharmmLennardJones` implements the ordinary Lennard-Jones pair
component of source `lj/charmm/coul/long/soft`. It multiplies the
[Beutler soft-core LJ law](softcore-lj.md) by the CHARMM energy switch.

```python
from matterweave import SoftCoreCharmmLennardJones

pair = SoftCoreCharmmLennardJones(epsilon=.2, sigma=1.1,
    activation=.3, exponent=2., softness=.5, inner=2., cutoff=3.5)
energy, radial_force = pair.radial(2.7)
derivative = pair.activation_derivative(2.7)
```

With `l=activation`, `n=exponent`, `a=softness`, `i=inner`, and `c=cutoff`,

```text
D = a*(1-l)^2 + (r/sigma)^6
B = 4*epsilon*l^n*(D^-2 - D^-1)
U = S*B
F = S*F_B - S'*B
```

Below the inner cutoff, `S=1` and `S'=0`. Between the inner and outer
cutoffs,

```text
S  = (c^2-r^2)^2*(c^2+2*r^2-3*i^2)/(c^2-i^2)^3
S' = 12*r*(c^2-r^2)*(i^2-r^2)/(c^2-i^2)^3
```

At and above the outer cutoff, energy, force and activation derivative are
zero. The force includes the derivative of the energy switch. Energy and
force join continuously at both boundaries; the energy's second radial
derivative can jump there. Activation derivatives differentiate `S*B` at
fixed geometry, using the endpoint rules of the Beutler model.

The inner cutoff is nonnegative and strictly below the positive finite
outer cutoff. Activation lies in `[0,1]`; exponent and sigma are positive;
epsilon and softness are nonnegative. Activation zero or epsilon zero
turns off this pair component. A softened overlap has zero force and is
accepted; an active unsoftened overlap is singular and fails. Molecular
LJ weights multiply the complete switched law. No tail correction is added.
The `none`, `energy_shift` and `force_shift` cutoff modes give the same law
because both switched energy and force vanish at the outer cutoff.

## CHARMM composition

The source style also includes a screened soft-core Coulomb term. Compose
[SoftCoreEwaldReal](softcore-ewald-real.md) with this pair model using the
same activation and exponent and a separately chosen Coulomb softness.
Source LJ softness is dimensionless; Coulomb softness has length-squared
units. Add matching reciprocal electrostatics explicitly when needed.
Activation zero disables the configured real-space components; physical
charges and separate reciprocal terms remain as configured.

Source CHARMM 1-4 interactions are **unsoftened**, separate dihedral terms.
They can remain active at pair activation zero. Configure existing
[CharmmDihedrals](charmm.md) with its explicit `pair_coefficients` for LJ14
and physical charges for Coulomb14. Apply the intended molecular exclusions
to ordinary pair components separately. This model has no `epsilon14` or
`sigma14` fields and does not infer a torsion or its weights from a bond graph.
The saved benchmark verifies this behavior against six actual source
trajectories at three pair activations and in orthogonal and tilted cells.

`RadialMixture` accepts complete explicit typed rows with independent
activations and switch parameters. Source mixing and coefficient import
are not inferred. `PeriodicImages` sums finite-cutoff translations and half
self images; use `ImageSpecialBonds` for physical image exclusions.
Owner and pair limits default to one million, with the usual geometric
and image-range bounds.

Exact rational contractions combine the base energy, force and switch
before conversion to floating point. The activation factor uses the same
120-digit scale as the Beutler model. This retains finite switched products
even when the unswitched energy or separate squared cutoff powers overflow.
Nonrepresentable final requested values fail explicitly.

Run-file style is `softcore_charmm_lj`, in potential-list or mapping form,
with constructor fields. Checkpoints retain parameters, full force/cell
work, rotational state, bath state and protocol progress. Examples cover
[points](../examples/softcore_charmm.json) and
[bodies](../examples/softcore_charmm_body.json). With NumPy installed, run
[the example script](../examples/softcore_charmm.py) with `--input` and a
new `--out` trajectory path.

## Source references and validation

References use revision `06428256f980b63d014d81b9ad973a6141976a1b`:
the [FEP manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst),
[pair_lj_charmm_coul_long_soft.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_charmm_coul_long_soft.cpp),
and [dihedral_charmm.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/MOLECULE/dihedral_charmm.cpp).
Both the manual and implementation were checked for switch derivatives,
soft-core activation, molecular scaling and unchanged explicit 1-4 terms.

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_charmm \
  --lmp build/reference-fep/lmp --out /tmp/softcore-charmm-results
```

The [saved benchmark](../benchmarks/results/softcore-charmm/README.md)
includes 128 matched source controls, 1,592 frames, high-precision energy,
force and activation derivatives, Cartesian and affine finite differences,
typed molecular weights, images and complete continuation. Separate actual
source audits retain undefined zero-charge overlap, tiny-dimensional-power
underflow and intermediate overflow near the switch boundary. Native uses
the conservative finite limiting values verified by the independent law.

## Range and execution cost

Radial underflow is handled before Cartesian and cell-work contractions,
so a rounded zero force does not discard representable virial or pressure.
Uniform evaluation uses a certified bounded cell-work sum with an exact
rational fallback. Typed tables and image compositions retain the same
range safeguard. These are reference kernels inside either execution backend;
see [measured costs and bounds](reference-performance.md).
