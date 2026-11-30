# Native charge equilibration

The [periodic charge wrapper](charge-schedule.md) adds explicit solve
intervals with complete fixed-charge forces between updates.

`ChargeEquilibration` (`qeq` in run files) equilibrates point or shielded
charges at every force evaluation, including trial positions during
minimization. It runs inside MatterWeave with the standard library. NumPy is
needed for array integration and checkpoints, not for the charge solver.
LAMMPS is used only for external validation.

The model includes both atomic self energy and pair electrostatics:

```text
E = sum_i (chi_i*q_i + eta_i*q_i^2/2) + sum_{i<j} q_i*q_j*C_ij(r)
sum_{i in particles} q_i = total_charge
point:    C_ij = coupling/r, r < cutoff
shielded: C_ij = coupling*T(r/cutoff)/(r^3 + (gamma_i*gamma_j)^(-3/2))^(1/3)
T(t) = (1-t)^4 * (1+4*t+10*t^2+20*t^3)
```

The shielded taper is algebraically equal to
`1-35*t^4+84*t^5-70*t^6+20*t^7`, with zero value and first three derivatives
at the cutoff. The implementation uses the factored form to reduce
cancellation near the cutoff. Point QEq has a hard energy cutoff. Its
energy can jump when a pair crosses the cutoff, including the accompanying
charge redistribution. Forces are the energy gradient between crossings.
Pairs exactly at the cutoff are omitted from both the native charge matrix
and pair energy. LAMMPS's QEq matrix uses an inclusive cutoff while its pair
styles use a strict cutoff; point charges can therefore differ at that
exact boundary.

`chi` is an electronegativity, `eta` a positive hardness, and `gamma` a
positive inverse length for shielding. Coefficients are per particle type.
They must all use the same consistent units as the rest of the simulation.
`coupling` defaults to one for both models; no unit conversion is automatic.
Use `coupling=14.4` to reproduce the interaction matrix in LAMMPS
`fix qeq/shielded`. Its source uses that numerical constant explicitly.

## Run a system

```json
{
  "version": 1,
  "box": [8, 8, 8],
  "positions": [[1,1.8,1.1], [1.1,1,1], [2.2,1.1,1], [2.4,1.9,1.7]],
  "velocities": [[0.1,0,0], [0,0.1,0], [0,0,0.1], [-0.1,0,0]],
  "masses": [1,2,1,1.5],
  "types": [1,2,1,2],
  "potentials": [{
    "style": "qeq", "method": "shielded", "cutoff": 2.5,
    "coefficients": [[1,2,15,0.8], [2,4,18,1.2]],
    "tolerance": 1e-12, "max_iterations": 200
  }],
  "dt": 0.002,
  "steps": 100
}
```

Point coefficients have three entries `[type,chi,eta]`; shielded rows have
four `[type,chi,eta,gamma]`. Additional charge-independent potentials, such
as LJ, bonds and angles, can be composed normally. This QEq model supplies
its own electrostatics. Combining it with Coulomb, Ewald, PPPM or CHARMM
1-4 electrostatics is rejected, since the charge solution would otherwise
fail to minimize the total energy. Custom Python terms that depend on
charges must declare `uses_charges = True` so this check can detect them.

`particles` optionally selects the particle IDs to equilibrate; run files
use zero-based particle rows. The default is every particle. Their sum is
`total_charge` (default zero). Other particles retain their supplied charges
and contribute to the electric potential, energy and forces. This is one
charge constraint, not a separate constraint per molecule. Supplied initial
charges are starting guesses for selected particles. They are replaced
even in the initial frame. Electrons do not add thermostat degrees of freedom.

Per-interaction or top-level `special_bonds.coul` weights scale the charge
matrix, energy and forces consistently. Unlike LAMMPS's generic QEq fix,
this model includes those weights in the charge solution itself. Use all
weights equal to one for a direct LAMMPS charge comparison.

The model accepts open, orthorhombic, triclinic and partially periodic
systems. Periodic nearest-image cutoffs cannot exceed half the shortest
periodic face height. Point overlaps are errors; shielded overlaps have
finite energy and zero pair force. No long-range sum or slab correction is
part of these QEq models.

## Parameter files, output and restart

Instead of inline coefficients, provide a relative local parameter file:

```json
{"style":"qeq", "file":"charge.params", "type_count":2,
 "method":"shielded", "coupling":14.4, "cutoff":3.2}
```

Supported lines are compact native rows or six-column LAMMPS rows
`type chi eta gamma zeta qcore`. Point QEq uses only `chi,eta`; shielded
uses `chi,eta,gamma`. Slater parameters `zeta,qcore` are ignored. Blank lines
and `#` comments are allowed. Type ranges `*`, `2*`, `*3`, `2*4` require
`type_count`; later lines override earlier ones. A specified type count
requires complete coverage. Numeric types can be sparse without type_count.
Other QEq methods and parameter formats are rejected.

Files are expanded into coefficients when the run is read. Checkpoints
embed the coefficients and converged charges, so restarting does not require
the original file. Input dependency protection prevents the CLI from
overwriting a parameter file with a checkpoint.

`evaluate(...).charges` contains the converged tuple when a charge provider
is present and is `None` for ordinary fixed-charge evaluations. The input
State remains immutable. `velocity_verlet` and `minimize` return States
containing the updated charges. Array Frames expose a read-only `charges`
array; dumps include the `q` column when charges are nonzero. Protocol stage
transitions and checkpoint continuation retain these values.

`model.solve(state)` returns a `ChargeSolution` with `charges`, `iterations`,
`residual`, and `chemical_potential`. The residual is the largest absolute
deviation of an active charge's energy derivative from their mean. It has
energy/charge units. `tolerance` bounds that residual, rather than LAMMPS's
relative CG residual. `chemical_potential` reports the mean derivative.

## Solver and limits

A sparse projected, diagonally preconditioned conjugate-gradient solver
enforces the group charge while equalizing its chemical potential. It
starts from the incoming charges. An incoming solution that already meets
charge and stationarity tolerances is kept exactly, allowing exact restarts.
The model converges before publishing a frame. Failure to meet tolerance
within `max_iterations` raises an error. The CLI stops and preserves the
previous checkpoint; it does not emit a frame with unconverged charges.

Positive hardness alone does not ensure stability, especially for point
charges at short distances. For up to 64 active particles the complete
charge-constrained Hessian is checked for a positive minimum. Larger
systems detect nonpositive curvature encountered by the iterative solve;
they do not perform a full spectral stability test. A converged residual
alone is not a certificate of stability for arbitrary larger parameter
sets. Parameter selection and validation remain the caller's responsibility.

This is self-consistent electrostatics with variable point or shielded
charges. For reactive bond orders and chemical reactions use the separate
[ReaxFF model](reaxff.md), which includes its own complete energy and charge
conventions. This standalone electrostatic model does not implement COMB,
Slater QEq, CTIP bounds, extended-Lagrangian charge dynamics, Drude dipoles,
or long-range coupling within this short-range model. The separate native
[LongRangeQEq](longrange-qeq.md) minimizes complete Ewald/PPPM energies.
MPI does not yet distribute the QEq solver.

[ChargeDynamics](charge-dynamics.md) wraps this complete energy for
constrained fictitious-mass charge propagation, with separate charge
kinetic energy and exact continuation. Its Hamiltonian evolution differs
from the inner damped/auxiliary source charge solvers.

## Validation and LAMMPS conventions

The [benchmark](../benchmarks/charge_equilibration.py) compares 64-particle
31-frame trajectories and static 64-particle triclinic and 216-particle
orthorhombic systems against LAMMPS 22 Jul 2025 Update 4. A separate dimer
check uses the exact neutral solution
`q1 = (chi2-chi1)/(eta1+eta2-2*coupling/r)`, `q2=-q1`.
[Measured results and reproduction command](../benchmarks/results/charge-equilibration/README.md)

LAMMPS's generic QEq fix changes charges but does not add atomic self energy
to ordinary pair thermodynamics. The benchmark adds that analytic self
energy to reference pair energy before comparing to MatterWeave. No energy
offset is fitted. Point validation uses `coul/cut`. Shielded validation
uses tapered `coul/shield`, one unique molecule ID per atom, shielding
`lambda_ij=sqrt(gamma_i*gamma_j)` and a dielectric of `1/14.4` in LJ units
to match the QEq kernel. All exclusion weights are one.

The point cutoff crossing in the trajectory produces an energy jump;
the shielded trajectory has a maximum drift per particle of 1.44e-13 over
the measured 30 steps. These measurements validate the implementation and
specified configurations, not a physical parameterization or long-time
sampling quality.

Conventions were checked against LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`: manual
[`fix_qeq.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qeq.rst),
[`pair_coul_shield.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul_shield.rst)
and source
[`fix_qeq.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/QEQ/fix_qeq.cpp),
[`fix_qeq_point.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/QEQ/fix_qeq_point.cpp),
[`fix_qeq_shielded.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/QEQ/fix_qeq_shielded.cpp),
and [`pair_coul_shield.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/INTERLAYER/pair_coul_shield.cpp).
The native configurable nonzero group charge, consistent exclusion weights,
atomic self energy and failure-on-nonconvergence are deliberate differences.
