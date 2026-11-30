# Joint charge and induced-dipole relaxation

`PolarizableQEq(coefficients, polarization, total_charge=0, particles=None)`
minimizes atomic charges and mutual induced dipoles in one constrained
energy functional. Charge-dipole cross response is included in the
minimum, forces, torques and all nine cell-work components.

```python
from matterweave import DipoleCut, InducedDipoles, PolarizableQEq

polarization = InducedDipoles(((1,.1),(2,.1)),
    DipoleCut(3., ((1,0.,0.,0.),(2,0.,0.,0.))))
potential = PolarizableQEq(((1,-.3,2.),(2,.3,2.)), polarization)
```

Rows are `(type,chi,eta)`, with finite electronegativity and positive
hardness. The complete energy is

```text
U(q,u) = sum(chi_i*q_i + eta_i*q_i^2/2) + U_InducedDipoles(q,u)
sum(q_i for i in particles) = total_charge
```

The selected charge group defaults to all particles. Other charges remain
fixed, while all induced components remain free according to their
polarizabilities. The selected sum is a single prescribed total, rather
than a separate constraint per molecule. Native arrays use zero-based
rows for IDs. The input State remains immutable.

The [polarization model](induced-dipoles.md) first supplies the exact
linear dipole response to each charge direction. Eliminating that
positive dipole block gives the complete relaxed charge Hessian, including
charge-dipole feedback. A dense Cholesky solve checks and minimizes its
charge-constrained form. The two positivity checks certify the full joint
minimum. Two stable independent charge and dipole blocks can still have
an unstable cross-coupled mode; that case is rejected even at zero field
and zero residual. No alternating-stationarity approximation is used.

Native response columns differentiate the quadratic functional
analytically; they do not estimate curvature from energy perturbations.
Independent columns are symmetrized only to average arithmetic roundoff.
The dipole factor is reused at fixed geometry while applying charge
directions. The standard-library reference algorithm uses dense quadratic
storage and cubic work in the combined numbers of charge and dipole
variables. `tolerance=1e-10` bounds the largest deviation of a selected
charge derivative from the group's mean. The nested dipole model has its
own absolute field-residual tolerance.

`solve(state_or_frame)` returns the ordinary `ChargeSolution`, including
charges, the projected residual and chemical potential. `iterations` is
one for a nontrivial dense charge solve and zero for a fixed single charge.
`dipole_solution(...)` returns the corresponding `InducedDipoleSolution`;
`space_dipoles(...)` returns the relaxed total laboratory moments.
Evaluations and saved Frames expose converged `charges`. Both charge and
dipole variables remain at their Born-Oppenheimer minimum and add no
mechanical temperature degrees of freedom. Forces and work differentiate
the full relaxed energy, including atomic and polarization self-energies.

Run files use `qeq_polarizable` with nested `polarization`. For example,
[this complete input](../examples/polarizable-qeq.json) uses synthetic
point-particle parameters. A local charge file can replace inline
`coefficients`; `from_file(path, polarization=..., type_count=None, ...)`
reads the same compact, six-column and wildcard rows as native point QEq.
Written hardness is the curvature `eta` in the energy above. Coefficients,
response parameters and group selection are embedded before checkpointing.
Original parameter and run files are unnecessary for exact continuation.

The nested model retains isotropic point particles, anisotropic rotating
bodies, permanent body dipoles, applied fields, ordinary molecular weights
and image-resolved translated exclusions. Primitive self images enter
both the relaxed charge response and induction. `include_charge_charge=False`
omits only the bare charge-charge term while retaining mixed response.
All electric interactions affecting the minimum must be inside the
combined model. Additional charge-dependent models are rejected;
charge-independent repulsion, bonds and loading remain composable.
Serial/array NVE/NVT/NPT, minimization, protocols and exact checkpoints
use the ordinary native interfaces.

For a neutral dimer with equal isotropic `alpha`, equal hardness `eta`,
electronegativities `(-chi,+chi)`, no permanent moments or applied field,
and pair dielectric `epsilon`, the independent solution is

```text
A(r) = eta - 1/(epsilon*r)
       - alpha/(epsilon^2*(r^4-2*alpha*r/epsilon))
q = chi/A(r),  charges = (q,-q)
mu = alpha*q/(epsilon*r^2)/(1-2*alpha/(epsilon*r^3))
U_min = -chi^2/A(r)
```

Both dipoles point from the positive site toward the negative site.
Stability additionally requires positive dipole and constrained charge
curvatures. The [benchmark](../benchmarks/polarizable_qeq.py) reconstructs
the full joint charge/dipole quadratics from unchanged source dipole
energy probes plus explicit self-energies, then solves them independently
of native response elimination. Source Lepton trajectories use the exact
jointly eliminated dimer energy, with separate charge and moment formula
checks. [Measurements and reproduction](../benchmarks/results/polarizable-qeq/README.md).

The nested model also supports [shifted-force response](shifted-induced.md)
and [complete Ewald/FFT response and slabs](longrange-induced.md).
This is undamped point polarization. It does not supply fitted
AMOEBA/HIPPO or reactive charge-dependent terms.
[Reactive polarization](reactive-polarization.md) separately supplies
complete joint COMB/ReaxFF charge and induced-dipole response.
[ChargeDynamics](charge-dynamics.md) supplies finite-mass charge
propagation with this complete energy and adiabatic dipoles. Damping
and independently propagated dipoles remain separate work.
References consulted: local `doc/src/fix_qeq.rst`,
`pair_dipole.rst`, `pair_amoeba.rst`, `src/QEQ/fix_qeq_point.cpp`,
`fix_qeq.cpp`, `src/DIPOLE/pair_lj_cut_dipole_cut.cpp` and
`src/AMOEBA/amoeba_induce.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. The joint native functional
and solver intentionally extend beyond the source's separate QEq fix.
