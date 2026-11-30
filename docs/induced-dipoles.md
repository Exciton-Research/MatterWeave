# Mutual induced point dipoles

`InducedDipoles(polarizabilities, electrostatics, field=(0,0,0))` minimizes
the complete finite-cutoff point-polarization energy at every evaluation.
It includes permanent charges and body dipoles, mutual induced fields,
the local polarization self-energy, applied fields, both body torques
and all nine cell-work components.

```python
from matterweave import DipoleCut, InducedDipoles

potential = InducedDipoles(
    polarizabilities=((1,.1),(2,.02,.03,.04)),
    electrostatics=DipoleCut(3., ((1,0.,0.,0.),(2,.01,.02,.03))),
    field=(.03,-.02,.01))
```

Polarizability rows are `(type,alpha)` for isotropic response or
`(type,ax,ay,az)` along the particle's body axes. Entries are nonnegative;
a zero entry fixes that induced component to zero. Each active type
requires a response row and a permanent moment row in `DipoleCut`.
With zero permanent moments and isotropic response, ordinary point
particles need no shape or orientation and retain their ordinary 3N
mechanical degrees of freedom. Anisotropic response or nonzero permanent
body moments requires semiaxes and quaternions. The response is explicit,
without automatic parameter or unit inference.

For induced body moments `u` and permanent moments `p`, the minimized
functional is

```text
U = U_DipoleCut(q, R*(p+u)) + sum(u_ia^2/(2*alpha_ia))
    - sum((R*(p+u))_i . E + q_i*x_i . E)
```

The variables exclude axes with zero polarizability. The mutual field
tensor is `(3*r_a*r_b/r^5-delta_ab/r^3)/dielectric`, including the same
pair weights and images as the energy model. The complete quadratic
Hessian is factored by a dense Cholesky solve. Its positive definiteness
is checked even at zero applied field; an unstable polarization saddle
is rejected. `tolerance` is the absolute residual bound in field units,
default `1e-11`. The solver uses the standard library and requires
O(M^2) storage and O(M^3) work for M active dipole components.

At the minimum, induced-variable derivatives vanish. Forces, torques and
work therefore differentiate the underlying multipole energy at the
solved moments plus the local self-energy. Induced moments are solved
variables rather than additional mechanical rotors. Polarizabilities
and permanent moments stay attached to the body axes. Applied charge
forces include coordinate work about the fixed origin, matching the
derivative of the complete energy under cell strain.

`solve(state)` returns an `InducedDipoleSolution` with induced and total
moments in body/laboratory coordinates, the residual and local self-energy.
`space_dipoles(state_or_frame)` returns solved total laboratory moments;
`induced_dipoles(...)` returns only the induced part. These methods
accept native `State` and saved array frames. The last identical state
may reuse its solution; restart needs no hidden solver history.

The electrostatic model can be `DipoleCut`, `DipoleShiftedForce`, `DipoleEwald`, analytic
`DipolePPPM`, or their supported `PeriodicImages` wrappers.
[Shifted-force response](shifted-induced.md) retains typed cutoff switches
through the mutual minimum.
[Long-range response and slabs](longrange-induced.md) retain the complete
periodic functional. Ordinary molecular weights and
image-resolved translated exclusions enter the complete quadratic form.
Primitive self images contribute to both the response and cell work,
with zero center force. The half-face cutoff bound applies without
`PeriodicImages`. Nonzero-dielectric scaling affects mutual and permanent
pair fields; the explicit applied field is not rescaled. Charges remain
fixed. With `include_charge_charge=False`, only the bare charge-charge
term is omitted; charge-dipole coupling still drives induction.

All electric terms affecting the minimum must be inside this model and
its `field`. Additional charge-dependent models, including a separate
charge solver or permanent dipole field, are rejected. Charge-independent
repulsion, bonded terms and loading can be composed normally. Native
minimization, point/body NVE/NVT/NPT, protocols and exact checkpoints work
through the usual interfaces. Run files use `induced_dipoles` with nested
`electrostatics`; [example](../examples/induced-dipoles.json).

This model is undamped point polarization. It does not read AMOEBA/HIPPO
parameter files or supply their damping, quadrupoles, bonded polarization
groups or short-range terms. Reactive coupling and extended induced-dipole dynamics need separate
support. Close configurations can have a polarization catastrophe; the
stability check reports that instead of returning a stationary saddle.
The separate [PolarizableQEq](polarizable-qeq.md) supplies joint finite-cutoff
charge and dipole relaxation within one complete functional.

The [benchmark](../benchmarks/induced_dipoles.py) independently reconstructs
complete polarization quadratics from unchanged source fixed-dipole energy
probes, adds the explicit local self-energy, and solves their minima outside
the native implementation. Separate source Lepton trajectories use the
closed-form, analytically eliminated isotropic charge-dimer energy under
NVE/NVT/selected-axis NPT. They are functional-equivalence controls rather
than AMOEBA-file comparisons. Body NVE/NVT/triclinic-NPT energy refinement,
analytic dimers/fields/self images, derivatives and exact continuation
complete the checks. [Measurements and reproduction](../benchmarks/results/induced-dipoles/README.md).

References consulted: local `doc/src/pair_dipole.rst`, `pair_amoeba.rst`,
`src/DIPOLE/pair_lj_cut_dipole_cut.cpp`, `src/AMOEBA/amoeba_induce.cpp`
and `amoeba_polar.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. The mutual-field equation is
the point-polarization limit; the native dense solve and undamped cutoff
model intentionally differ from source AMOEBA's full force field and
iterative solver.
