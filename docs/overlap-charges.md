# Native QTPIE and relative-potential QEq

`QTPIE` (`qtpie`) and `RelativeQEq` (`qeq_relative`) use normalized Gaussian
orbital overlaps to compute effective atomic electronegativities. They
provide complete conservative electrostatic energies, analytic forces,
all nine cell-work components and charge equilibration inside MatterWeave.
ReaxFF supports both through `charge_method` and embedded Gaussian exponents.

```python
from matterweave import QTPIE, RelativeQEq, ReaxFF

charge_model = QTPIE(((1,3.,25.,1.,.224), (2,7.,28.,1.2,.5434)),
                     cutoff=8., field=(.1,0.,0.))
reactive = ReaxFF.from_file("qeq_ff.water",
    type_elements=((1,"O"),(2,"H")), charge_method="qtpie",
    gaussian_file="gauss_exp.txt", field=(.03,-.02,.01))
```

Standalone coefficients are `(type,chi,eta,gamma,alpha)`: chi and hardness
eta in eV, gamma in inverse Angstrom, and orbital exponent alpha in
inverse square Bohr radii. Eta is already twice the atomic hardness stored
in a ReaxFF force field. Eta, gamma and alpha must be positive and finite;
zero exponents are rejected. Every particle type needs one coefficient row.
The conversion factor from inverse square Bohr radii to inverse square
Angstrom is the reference's `3.571064831`.

`QTPIE.from_files(parameter_file, gaussian_file, **options)` and the
corresponding `RelativeQEq` method read separate `type chi eta gamma`
and `type alpha` files. Each Gaussian type occurs exactly once and matches
the parameter types. ReaxFF accepts `gaussian_file` through `from_file`,
or explicit `gaussian_exponents=((type,alpha),...)` for every included
mapped type. Duplicate or missing entries are rejected; null types need
no exponent and do not participate in overlaps. Comments and Fortran
exponents are supported in Gaussian files. Run-file paths are relative:

```json
{"style":"qtpie", "file":"charge.params", "gaussian_file":"gauss.txt",
 "cutoff":8.0, "field":[0.1,0.0,0.0]}
```

```json
{"style":"reaxff", "file":"qeq_ff.water", "charge_method":"qeq_relative",
 "gaussian_file":"gauss_exp.txt", "type_elements":[[1,"O"],[2,"H"]],
 "field":[0.03,-0.02,0.01], "field_scale":1.2}
```

Inline coefficients/exponents also work. Source files are embedded into
run specifications and checkpoints; exact continuation does not need them.

## Equations and forces

For converted exponents `a_i`, the overlap is

```text
S_ij = [2*sqrt(a_i*a_j)/(a_i+a_j)]^(3/2)
       * exp[-a_i*a_j*r_ij^2/(a_i+a_j)]
Z_i = 1 + sum_j!=i S_ij
QTPIE:       chi_eff_i = sum_j (chi_i-chi_j-beta*E.delta_ij)*S_ij/Z_i
RelativeQEq: chi_eff_i = chi_i + sum_j (-beta*E.delta_ij)*S_ij/Z_i
```

`delta_ij` is `r_i-r_j`, using the nearest image in periodic directions;
`beta` is `field_scale` (default one). Self overlap is one. Without a
field, RelativeQEq is ordinary shielded QEq. QTPIE instead suppresses
long-range charge transfer; a separated neutral heteronuclear dimer's
charges vanish with its orbital overlap. It does not impose separate
neutrality on arbitrary fragments as ACKS2 does.

The model energy is `sum chi_eff_i*q_i + q.H.q/2`, with the same shielded
Coulomb Hessian and seventh-order taper as native shielded QEq. The
standalone default Coulomb coupling is `14.4` eV Angstrom. Charges minimize
this **reported energy** subject to `sum(q)=total_charge` (default zero).
`field` is a constant vector in eV per elementary charge per Angstrom,
equivalent to V/Angstrom. No unit conversion is automatic. `energy_scale`
multiplies energies, forces and work without moving the charge minimum.

Because `chi_eff` depends on geometry, forces include its derivatives,
including derivatives of the normalization `Z_i`. The uniform field also
contributes through nearest-image potential differences. This produces
balanced pair forces and permits periodic boundaries along the field.
Do not add a second `q*E` force or an absolute `sum q*phi` energy: the
field already appears in the effective charge energy. The field is held
fixed in the laboratory frame during cell derivatives, so its cell-work
tensor can be nonsymmetric. `Evaluation.virial_lower` carries yx, zx, zy;
`virial` retains xx, yy, zz, xy, xz, yz.
Point-particle triclinic/stress pressure integration retains that lower
tensor for cell work, just as rigid-body integration does. Frame
`integration_virial` and `integration_virial_lower` expose the complete
force-work tensor when a point model supplies nonsymmetric components.
Older point trajectories that discarded those components continue with
the corrected work law; current checkpoints continue exactly.

ReaxFF retains its base thirteen energy components and adds
`overlap_electronegativity = 23.02*sum(q_i*(chi_eff_i-chi_i))`.
Its derivatives are added to the full reactive force and work. The charge
Hessian coupling is `332.06371/23.02`, consistent with the reported
reactive energy. `equilibrate_charges=False` holds supplied charges fixed
while still evaluating the geometry-dependent effective electronegativity
and its force. `effective_electronegativities(state)` reports the current
values without changing charges.

## Reference conventions and scope

LAMMPS `fix qtpie/reaxff` and `fix qeq/rel/reaxff` supply these effective
values to their charge equations, but `pair_style reaxff` retains its
absolute-chi self energy and force. `fix efield` supplies ordinary `q*E`
forces. Native QTPIE/QEqR deliberately report the conservative effective-chi
energy and its complete derivatives. Charges match equivalent charge
equations; **energies, forces and trajectories are not drop-in numerical
matches for that reference combination**. The benchmark records the raw
differences, validates the reference base energy/forces separately and
checks the full native energy derivatives. This distinction is part of
the API, rather than an optional hidden correction.

As with native ReaxFF QEq/ACKS2, its variational Coulomb ratio differs from
the source charge solver's rounded `14.4`. Standalone comparisons use an
unmodified reference. Reactive charge comparisons use the previously
published isolated solver-constant patch; pair code remains unchanged.
[Reproduction and full measurements](../benchmarks/results/overlap-charges/README.md).

A common overlap-neighbor radius
`sqrt(20*log(10)/min(a_i))` bounds omitted overlaps by `1e-10`, following
the reference. Weights inside that common radius are evaluated directly;
there is no individual-weight switch. Truncation can introduce tiny
energy/force jumps at that radius. It can exceed the Coulomb cutoff;
**both radii** must fit within half each periodic face spacing. One image
per pair is used. Open boundaries, independently periodic axes and
restricted triclinic cells are supported.

The projected charge solver, stability checks and residual reporting are
those of [native QEq](charge-equilibration.md). Cached converged charges
are retained exactly. The standard library supports scalar forces,
minimization and dynamics. NumPy adds array integration, NVT, every native
NPT mode, protocols and exact restart. These models compose with
charge-independent potentials. Additional charge-dependent potentials
are rejected because they would change the charge equations.

The [charge dynamics wrapper](dynamic-charge-families.md) propagates
finite-inertia charges, including selected subsets and the full effective
chi energy. Selected subsets in the equilibrium solver, spatially
varying/time-dependent fields, long-range electrostatic coupling and
distributed force kernels remain outside this implementation's scope. The uniform-field
energy defined here is the overlap-relative charge energy; it is not a
complete dielectric/material model on its own.

## Validation and references

Independent analytic dimers check charge, minimum energy, force and
dissociation. A dense augmented charge solve checks mixed four-site
clusters and fields. Tests check every Cartesian and nine cell derivatives,
nonzero total charge, periodic-image invariance, homonuclear neutrality,
zero-field QEq equivalence, unstable stationary points, nonconvergence,
minimization and quadratic timestep convergence of energy error.
Standalone and reactive models restart exactly in NVE, NVT and all four
pressure modes; protocols continue after deleting parameter files.

Both `doc/src/fix_qtpie_reaxff.rst` and
`doc/src/fix_qeq_rel_reaxff.rst`, plus
`src/REAXFF/{fix_qeq_reaxff,reaxff_nonbonded}.cpp` and `src/fix_efield.cpp`
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026). The manuals cite Chen, *Theory and applications of
fluctuating-charge models*, University of Illinois at Urbana-Champaign
(2009); Lalli and Giusti, J. Chem. Phys. 162, 174311 (2025); and
Aktulga et al., Parallel Computing 38, 245-259 (2012).
[QTPIE manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qtpie_reaxff.rst),
[relative-potential QEq manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qeq_rel_reaxff.rst).
