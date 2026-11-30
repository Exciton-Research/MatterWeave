# Reactive charge and induced-dipole response

`ReactivePolarization` / `reactive_polarization` minimizes a supplied
COMB, COMB3 or ReaxFF charge energy together with mutual induced dipoles:

```text
U(q,mu) = Ureactive(q) + Upolarization(q,mu)
sum(q[selected]) = total_charge
```

This defines an explicit combined functional. Published COMB/COMB3/ReaxFF
parameters are retained, and users supply additional polarizabilities
and dipolar interactions. Their original fits do not establish the
accuracy of that added polarization for a material.

```python
from matterweave import COMB, DipoleCut, InducedDipoles, ReactivePolarization

reactive = COMB.from_file("ffield.comb", type_elements=((1,"Si"),(2,"O")))
polarization = InducedDipoles(
    ((1,0.0005),(2,0.0005)),
    DipoleCut(6, ((1,0,0,0),(2,0,0,0)),
              dielectric=1/14.399645, include_charge_charge=False))
potential = ReactivePolarization(reactive, polarization)
```

Run files nest native specifications under `reactive` and `polarization`.
The [runnable example](../examples/reactive-polarization.json) imports
published COMB coefficients through a relative nested file path. Every
coefficient, response choice and nested model is embedded in checkpoints;
restart and future protocol stages do not reopen the original files.
Nested input paths are also protected from accidental output overwrite.

## Compatible energies and units

The reactive model owns the complete charge-charge energy, including its
shielding, short-range charge dependence and atomic self-energy. The
nested dipolar kernel must set `include_charge_charge=false`; a second
point charge-charge term is rejected. The additional energy contains
charge-dipole and dipole-dipole interactions, induced self-energy,
permanent dipoles and any explicitly supplied field. Other
charge-dependent companion potentials are rejected.

COMB and [COMB3](comb3.md) support their complete nonlinear charge functionals and explicit
energy conventions. ReaxFF supports `qeq`, `qtpie` and `qeq_relative`
charge energies. ACKS2's auxiliary kinetic constraints require a separate
joint formulation and are rejected here. ReaxFF now also exposes
`charge_gradient(state, charges=None)` for these three complete scaled
charge energies.

Both functionals must use the same energy, length and charge units. With
published COMB's eV/angstrom units, a point dipolar coupling of 14.399645
uses `dielectric=1/14.399645`. Published ReaxFF's kcal/mol/angstrom
coupling is 332.06371. Polarizability controls the induced self-energy
`0.5*mu^2/alpha`, so choose its units consistently with that kernel.
Changing only the reactive `energy_scale` changes the relative strengths
and therefore generally changes the combined minimum. No implicit unit
conversion or polarizability fit is supplied.

`polarization.field` supplies the ordinary uniform charge and dipole
field energy. A field already present in the reactive model remains
additive, including COMB's ordinary field and ReaxFF's overlap-relative
fields. Set those fields according to the intended total functional.

## Joint minimum and derivatives

For each charge vector, the stable linear dipole equations are solved
completely. Eliminating those moments gives their exact relaxed quadratic
charge functional. The outer solver minimizes that functional together
with the reactive charge energy, including COMB's nonlinear amplitudes
and soft bounds. It uses analytic charge gradients and a deterministic
constrained search from a uniform charge state. It does not alternate
independently equilibrated charge and dipole models.

Both the dipole Hessian and the constrained relaxed charge Hessian must
be positive definite. This detects a joint polarization instability even
when the two separate models are stable. Nonlinear response establishes
a stable local minimum from the prescribed cold start, with no guarantee
of a unique global minimum. Finite differences of analytic charge
gradients supply the local Newton/stability matrix; Cartesian forces,
body torques and full cell work remain analytic derivatives of the
combined energy at its joint stationary point.

`particles` selects particle IDs whose sum is `total_charge`. Otherwise
all sites included in the reactive element mapping participate. Other
charges remain fixed; ignored reactive types can still have an explicitly
supplied dipolar response. The total charge defaults to the reactive
model's value. The outer response options control this combined solve;
the inner model's charge iteration settings and selections are not used.
`equilibrate_charges=false` freezes supplied charges while retaining
complete induced-dipole response.

Default charge `tolerance` is `1e-9` in the combined energy/charge units,
with `max_iterations=500`. The nested polarization retains its separate
linear residual tolerance. The charge line search accounts for large
chemical-potential contributions when the net charge energy nearly
cancels, allowing the requested residual to be reached without loosening
it. Charge state and cached response never depend on previous selected
input charges.

`solve(state)` reports equilibrium charges, iterations, residual and
chemical potential. `dipole_solution(state)`, `space_dipoles(state)` and
`induced_dipoles(state)` report the moments at that same charge minimum.
`charge_gradient(state, charges=None)` differentiates the complete
reactive-plus-relaxed-polarization energy at the supplied charges.

Point and body-anisotropic responses retain the supported dipolar
cutoff, shifted-force, Ewald, analytic FFT and slab functionals. The
reactive neighborhood still obeys its own minimum-image cutoff and
triplet/graph restrictions. A nested image-aware dipolar kernel does
not add primitive-image graphs to the reactive model. Independently
propagated dipoles, charge-dependent polarizabilities, damping fitted to
a reactive force field and ACKS2 joint kinetic response remain separate
features.

[ChargeDynamics](charge-dynamics.md) can propagate finite-mass charges
with this complete joint energy while retaining adiabatic dipoles.

## Validation

The [archived benchmark](../benchmarks/results/reactive-polarization/README.md)
checks 12 neutral/charged symmetric systems: four COMB oxides and ReaxFF
water/bent carbon dioxide. Unchanged LAMMPS supplies reactive energies;
an independent NumPy Cartesian dipole matrix supplies polarization.
Energy-only reference minimizations use 804 source samples, independently
of the native analytic charge solver. Maximum charge/minimum-energy
differences are `2.30e-8` / `1.88e-12`, and moment differences are below
`1.39e-17`.

After the independently documented COMB lookup correction, combined
energies agree within `1.88e-12`. Raw reactive energy/force differences
remain in the archive and reach `9.42e-3` / `0.974` for COMB. Independent
four-point derivatives use 720 source energy probes plus the independent
polarization functional. They agree with native relaxed forces and work
within `1.07e-7` / `6.52e-8`. This is component-based validation of the
specified combined functional, not a claim that the source has the same
joint reactive/dipole solver.

Twelve fixed-duration energy refinements give ratios `3.98621` through
`4.10279` when halving dt; all 36 NVE/NVT/NPT continuations are exact.
Unit tests add a known nonlinear quartic/dipole minimum, joint
instability, all three ReaxFF charge gradients, fixed groups, fields,
zero response, body torque, all nine work components, Ewald/FFT charged
slabs, cancelling-energy trajectories and deleted-file body protocols.

References: [COMB conventions](comb.md), [ReaxFF conventions](reaxff.md),
[mutual polarization](induced-dipoles.md), [joint quadratic response](polarizable-qeq.md),
LAMMPS manuals [COMB](https://docs.lammps.org/pair_comb.html),
[ReaxFF](https://docs.lammps.org/pair_reaxff.html) and
[dipole interactions](https://docs.lammps.org/pair_dipole.html);
source `src/MANYBODY/pair_comb.cpp`, `src/REAXFF/reaxff_nonbonded.cpp`,
`reaxff_forces.cpp`, `reaxff_bond_orders.cpp`,
`src/DIPOLE/pair_lj_cut_dipole_cut.cpp` and the kernel references in the
linked native polarization docs, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
