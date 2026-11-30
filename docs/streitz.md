# Slater-density and Streitz-Mintmire electrostatics

`StreitzMintmire` (`streitz`) implements the Wolf/DSF electrostatic part
of the Streitz-Mintmire model with Slater 1s charge densities, nuclear-core
terms, atomic self energy and variational charges. Compose it with a
separately parameterized charge-independent EAM or other short-range
model. Coordinates alone do not assign the chemistry or parameter fit.

`SlaterQEq` (`slater_qeq`) implements the charge kernel of LAMMPS
`fix qeq/slater`, with a complete conservative energy and analytic forces.
The reference charge fix and `pair_style coul/streitz` use different
cutoff corrections. These native classes expose that distinction explicitly.

```python
from matterweave import StreitzMintmire, SlaterQEq, EAM

charge = StreitzMintmire.from_file("AlO.streitz",
    type_elements=((1,"Al"),(2,"O")), cutoff=12., alpha=.3,
    summation="dsf", taper_width=2.)
metal = EAM.from_setfl("AlO.eam.alloy", type_elements=((1,"Al"),(2,"O")))
potentials = [charge, metal]
```

Inline coefficients are `(type,chi,eta,zeta,qcore)`. Chi and hardness eta
use energy units, zeta inverse distance, and qcore elementary-charge units.
The default coupling `14.399645` follows the reference's eV/Angstrom metal
units. The supplied Streitz files contain `element chi eta gamma zeta
qcore`; gamma is retained only for format checking and is unused. Type
mapping defaults to file order. All coefficients are embedded into saved
specifications and checkpoints. No source files or LAMMPS executable are
needed at runtime.

```json
{"style":"streitz", "file":"AlO.streitz",
 "type_elements":[[1,"Al"],[2,"O"]], "cutoff":12.0,
 "alpha":0.3, "summation":"dsf", "taper_width":2.0}
```

`SlaterQEq` uses the same arguments and file format, with defaults
`alpha=.2`, `summation="cut"`. Numeric type labels in six-column QEq
parameter files work in file order; wildcard type ranges are not supported
by this reader. Use `coefficients` inline for an explicit type table.

## Energy and radial integrals

Let `P_i(r)` be the potential of a normalized Slater density at a point,
`J_ij(r)` its density-density Coulomb integral, and
`C_ij=J_ij-1/r`. Then

```text
P_i(r) = [1-exp(-2*zeta_i*r)*(1+zeta_i*r)]/r
J_ii(r) = 1/r - exp(-2*zeta_i*r)
          * [1/r + zeta_i*(11/8 + 3*zeta_i*r/4 + zeta_i^2*r^2/6)]
A_i(r) = P_i(r)-J_ij(r)
p(r) = erfc(alpha*r)/r
w_self = erfc(alpha*rc)/(2*rc) + alpha/sqrt(pi)
```

The unequal-exponent integral follows the analytic Slater expression in
the reference implementation. Equal exponents use their exact limit.
Power-series forms preserve small-separation values and derivatives;
close unequal exponents and small unequal-exponent separations use
adaptive-precision Decimal arithmetic to avoid cancellation. In
particular `J_ii(0)=5*zeta_i/8` and `P_i(0)=zeta_i`. Kernel diagnostics
support these limits; shifted full models reject overlapping centers,
where the linear cutoff corrections can leave an undefined radial force.

Define a force-shifted correction `F[f]=f(r)-f(rc)-(r-rc)*f'(rc)`.
The Streitz pair Hessian is

```text
Wolf: K_ij = coupling * [p(r)-p(rc) + F[C_ij]*T(r)]
DSF:  K_ij = coupling * [p(r)-p(rc)-(r-rc)*p'(rc) + F[C_ij]*T(r)]
chi_eff_i = chi_i + coupling*sum_j qcore_j*F[A_i](r_ij)*T(r_ij)
H_ii = eta_i - 2*coupling*w_self
E = sum_i chi_eff_i*q_i + sum_i H_ii*q_i^2/2 + sum_i<j K_ij*q_i*q_j
```

The Mei taper is one below `rc-taper_width`, zero above rc and
`(1-x)^3*(1+3*x+6*x^2)` in between. A zero width preserves the reference's
untapered corrections. Wolf shifts the damped point energy by a constant;
DSF also makes its radial derivative zero at the cutoff. Both include
analytic derivatives of Slater integrals, core corrections and taper.
Core-core terms are omitted as in the reference, because those belong
in the separately fitted short-range material potential.

`SlaterQEq` instead follows the reference charge-fix kernel: `cut` tapers
`p+C_ij`; DSF adds its point shift but leaves the Slater correction
unshifted; Wolf uses the reference's average directional point-density
slope in its Slater correction. Its core coefficient uses raw `A_i` for
cut/DSF and `A_i(r)-A_i(rc)` for Wolf. All modes retain the same atomic
self correction. A nonzero taper in native cut mode is an additional
native option; the reference fix exposes taper width only with Wolf/DSF.
These differences are why the native Streitz variational charges are
not generally the output of the reference `fix qeq/slater`.

## Charge solver, units and execution

Charges minimize the complete reported quadratic energy at fixed
`sum(q)=total_charge`. `particles` optionally selects scalar particle IDs
(or array/run-file row indices); other supplied charges remain fixed and
contribute to the selected atoms' electrostatic potential. The constraint
applies only to the selected charges. Positive eta/zeta and positive
self-corrected atomic hardness are required. Projected conjugate gradients
check residuals, small-system constrained stability, and encountered
large-system curvature as described for [native QEq](charge-equilibration.md).
A saved converged solution is retained exactly. `solve` returns charges,
iterations, residual and chemical potential; nonconvergence raises an error.

`equilibrate_charges=False` uses supplied charges. `energy_scale` multiplies
all energies, forces and virials without changing the minimum. These
complete electrostatic models compose with charge-independent terms;
additional charge-dependent models are rejected. Each particle type
requires coefficients; null-type exclusions are not implemented here.

The engine converts no masses or units implicitly. With eV, Angstrom
and ps, multiply amu by `1.0364269e-4` for the native mass. Temperature
is in energy units and pressure in eV/Angstrom^3; the reference metal
pressure conversion is `1602176.5` bar per native unit. Use a timestep
appropriate to the material and check convergence.

Scalar and NumPy minimization/dynamics, NVE, NVT, all four native pressure
modes and staged protocols carry charges and exact restart settings.
Open boundaries, independently periodic axes and restricted triclinic
cells use one nearest image per pair; the cutoff must fit within half
each periodic face spacing. Long-range Ewald/PPPM Slater charge response,
multiple periodic images, external-field coupling and distributed force
kernels remain outside these classes. The
[charge dynamics wrapper](dynamic-charge-families.md) advances their
complete finite-inertia charge Hamiltonians, including core and self terms.

## Reference force convention and validation

The reference Wolf and DSF routines subtract `dwoself=p'(rc)` again
from the point-Coulomb force derivative. This term is absent from the
derivative of their reported energy. Native forces differentiate that
reported energy. The benchmark records the raw difference and the
specific extra source pair force
`coupling*q_i*q_j*p'(rc)*delta_ij/r`, including its work tensor, rather
than hiding it in a tolerance. Native Cartesian and cell derivatives
are also checked independently by energy differences.

`SlaterQEq` charges are compared directly with unmodified `fix qeq/slater`
for Al/O and Ga/N parameters. Streitz charge minima are independently
reconstructed from reference **pair energies** at positive/negative basis
charges and pair sums, without using its charge fix. Fourier-space
quadrature of the two normalized densities independently checks radial
integrals, including equal/near-equal exponents and small separations.
Tests cover nonzero total charge, fixed external charges, scaling,
minimization, scalar/array agreement, every native pressure mode and
continuation after deleting force-field files.
[Benchmark and results](../benchmarks/results/streitz-materials/README.md).

Both `doc/src/pair_coul.rst` (Streitz section) and `doc/src/fix_qeq.rst`,
plus `src/KSPACE/pair_coul_streitz.cpp`, `src/QEQ/{fix_qeq,fix_qeq_slater}.cpp`
and `src/math_special.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The primary material reference is Streitz and Mintmire,
Phys. Rev. B 50, 11996-12003 (1994), as cited by the
[reference manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst).
