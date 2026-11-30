# Second-generation COMB

`COMB` / `comb` evaluates the second-generation COMB energy, including
charge-dependent repulsive and bond-order attraction, Legendre and
bond-bending corrections, oxide repulsion, coordination corrections,
atomic charge polynomials, soft charge bounds, Slater electrostatics and
the fitted short-range charge-field terms. It supplies analytic forces
and cell work from the complete energy. [COMB3](comb3.md) supplies the
third-generation model and its C/O/H libraries separately.

[Reactive polarization](reactive-polarization.md) can add an explicit
mutual induced-dipole functional and minimize the joint response.

```python
from matterweave import COMB, evaluate

potential = COMB.from_file("ffield.comb", type_elements=((1, "Si"), (2, "O")))
result = evaluate(state, [potential], virial=True)
print(result.energy, result.charges, result.forces)
```

Run files accept `{"style":"comb","file":"ffield.comb",
"type_elements":[[1,"Si"],[2,"O"]]}`. Alternatively, `records` contains
three element names and 46 coefficients per row, in source order.
Fortran D exponents, comments and wrapped records are accepted in files.
Types map explicitly to case-sensitive element names; `null` or `"NULL"`
ignores a type. Every ordered triplet of included elements must exist.
The distributed seven-element file contains fitted subsets rather than
all possible mixed triplets, so select the relevant material explicitly.
Masses and other unit conversions are never inferred from element names.

Parameters, mappings and all solve options are embedded in native
specifications and checkpoints. Continuation does not reopen the original
force-field or run file. The [example](../examples/comb.json) uses the
archived unchanged published force field.

## Units and charge response

The published source parameters use angstroms, eV and elementary charges.
Defaults are `coupling=14.399645` and `alpha=0.2` in those units. Native
dynamics requires masses in the corresponding inertial units; converting
source metal masses in Da requires multiplying by `1.0364269e-4` for
times in ps. Source pressure in bar divided by `1.6021765e6` gives eV/A^3.
`energy_scale` multiplies energies, forces and work after charge response;
it leaves equilibrium charges and the fitted-unit solve tolerance unchanged.

Charges minimize the full nonlinear functional under one selected charge
sum. `particles` selects particle IDs, `total_charge` sets that selected
sum, and other sites retain their supplied charges. Ignored types retain
their charges and contribute no COMB energy. With no selection, all
included sites participate. `equilibrate_charges=false` uses fixed supplied
charges. The default tolerance is `1e-10` and `max_iterations` is 500.
`field=[Ex,Ey,Ez]` adds `-sum(q_i E.r_i)` to this same functional, with
its charge response, Cartesian force and complete nine-component work.

The solver starts from the uniform constrained charge state independently
of charge history. It uses analytic charge gradients, a constrained BFGS
search and local Newton refinement. Curvature differences analytic charge
gradients; Cartesian forces are analytic. A nonpositive constrained
Hessian, nonfinite values or failure to converge raises an error. This
checks a stable local minimum reached from the specified cold start;
nonlinear fits do not guarantee a unique global minimum. `solve(state)`
reports charges, iterations, residual and chemical potential in fitted
energy units. `charge_gradient` returns the gradient of the scaled energy.

The atomic polynomial is `chi*q + dj*q^2 + dk*q^3 + dl*q^4 + dm*q^6`,
including the source electrostatic self correction. Source bounds at
`0.9*QL` and `0.9*QU` add quartic penalties; they are soft penalties, not
hard clipping. All charge-dependent short-range amplitudes participate
in the solve. Add charge-independent interactions only: a second
charge-dependent potential would count an incompatible charge energy and
is rejected.

## Energy and source conventions

Native Slater density integrals are analytic, including the equal-exponent
limit. The source uses a 0.001-angstrom lookup table with distinct energy
and force interpolation. Native replaces that table with the analytic
integral and its derivative. Both retain the source shifted Slater overlap
term and global electrostatic self correction.

The default `coulomb_mode="energy_shift"` retains the source energy's
shifted point-erfc term. The source point force also subtracts a constant
from F/r that is absent from that energy's derivative. Native derives the
force from the retained energy. `coulomb_mode="force_shift"` adds
`0.5*c*(r^2-rc^2)` to the point kernel, where c is its source force-shift
constant, making that point contribution consistent with the intended
shifted force. The analytic overlap contribution retains its own source
force shift. Neither choice adds a long-range Ewald or mesh model.

Native also differentiates the stated energy for the oxide and
coordination corrections. The source's Ti oxide repulsion, some Hf
product derivatives, charge derivative of added repulsion, and integer
coordination correction do not all differentiate that energy. Thus exact
source force or source `qeq/comb` agreement is not a validation criterion
for those branches. The benchmark retains the raw differences and checks
independent source energy derivatives and energy-only charge minima.

Some source branch definitions are not globally smooth. In particular,
the lower oxide cosine window returns zero below its interval, uses a
decreasing cosine inside, then returns one above. Integer coordination
counts can change abruptly. Native retains these energy definitions and
their derivatives within each branch; energy conservation across a
discontinuous branch is not promised. Fitted type-dependent cutoffs must
also be assessed when changing parameter sets.

Source Cu/O variants with negative flags can mutate pure-element cutoffs
once a close mixed contact appears. `reduced_elements=[...]` instead
selects a fixed pure-element cutoff variant explicitly; it never changes
with trajectory history. The archived published file has no negative
flags and does not invoke that mutation. Native triplet lookup is
independent of file order; source controls retain the source self-record
order because its Slater table assumes that order matches type mapping.

The model uses minimum-image neighbors in cells large enough for its
cutoff. Many-body primitive-image graphs, distributed evaluation and
COMB3 are outside this style's current scope.
[ChargeDynamics](charge-dynamics.md) separately wraps the complete COMB
energy for finite-mass charge propagation and phase continuation.

## Validation

The [archived benchmark](../benchmarks/results/comb/README.md) contains
30 neutral/charged published controls spanning all seven pure elements,
tetrahedral silicon, four oxides, overcoordination and two ternary systems.
Independent electrostatic table corrections reduce source energy
differences below `4.41e-13`. All charged controls and selected neutral
oxide controls are checked against four-point source energy derivatives:
maximum force and affine-work errors are below `2.30e-8` and `2.26e-8`.
Raw source force/work differences reach `6.70`/`13.72`; those values are
retained rather than described as native/source force agreement.

Four symmetric oxide charge minima independently minimize corrected source
energies. Their charge differences are below `3.30e-8` and energy
differences below `1.83e-12`. Three neutral source trajectories match
after explicit inertial-mass and pressure conversion. Five energy
refinements and 18 NVE/NVT/NPT/source-trajectory continuations check native
integration and exact restarted state, including charges and pressure.
Unit tests additionally cover a known nonlinear quartic minimum, unstable
charge response, all nine cell-work components, fields, fixed groups,
ignored overlapping sites, record order, energy scaling and continuation
after deleting source files.

References: LAMMPS manuals [COMB](https://docs.lammps.org/pair_comb.html)
and [COMB charge response](https://docs.lammps.org/fix_qeq_comb.html),
source `src/MANYBODY/pair_comb.cpp`, `pair_comb.h`, `fix_qeq_comb.cpp`
and published `potentials/ffield.comb`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
