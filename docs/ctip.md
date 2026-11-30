# Native CTIP ionic electrostatics

`CTIP` (`ctip`) supplies the complete CTIP electrostatic energy, shielded
Coulomb interactions with a second-derivative cutoff shift, soft atomic
charge-bound penalties and variational charges. Compose it with the
separately fitted short-range EAM/FS material model. No external executable
is required for charge solving, forces or dynamics.

```python
from matterweave import CTIP, EAM

charge = CTIP.from_file("NiO.ctip", type_elements=((1,"Ni"),(2,"O")),
                        cutoff=12., alpha=.3)
material = EAM.from_fs("NiO.eam.fs", type_elements=((1,"Ni"),(2,"O")))
potentials = [charge, material]
```

Inline coefficient rows are `(type,chi,eta,gamma,qmin,qmax,omega)`.
The file format is `element chi eta gamma zeta qcore qmin qmax omega`;
zeta and qcore are unused by this model. All values must be finite;
eta and gamma are positive, omega nonnegative, and qmin must not exceed
qmax. Type mapping defaults to file order. Every particle type requires
coefficients. Null-type exclusions and wildcard type ranges are not
implemented by this reader.

```json
{"style":"ctip", "file":"NiO.ctip", "type_elements":[[1,"Ni"],[2,"O"]],
 "cutoff":12.0, "alpha":0.3, "tolerance":1e-11,
 "max_iterations":1000, "max_cycles":50}
```

Paths are relative to the run file. All coefficients and solver settings
are embedded in specifications/checkpoints, so restart works after deleting
the parameter file. Native EAM/FS, setfl, funcfl and ADP readers accept
atomic metadata containing only atomic number and mass, with optional
lattice descriptions. Missing descriptive fields cannot consume the first
numeric table value; this includes the supplied NiO EAM/FS file.

## Energy and force law

For `gamma_ij=sqrt(gamma_i*gamma_j)`, define

```text
g_ij(r) = (r^3+gamma_ij^(-3))^(-1/3) - erf(alpha*r)/r
K_ij(r) = coupling * [g_ij(r)-g_ij(rc)-(r-rc)*g'_ij(rc)
                     -(r-rc)^2*g''_ij(rc)/2], r < rc
H_ii = eta_i - coupling*[g_ii(rc)-rc*g'_ii(rc)
                        +rc^2*g''_ii(rc)/2 + 2*alpha/sqrt(pi)]
penalty_i(q) = omega_i * [q-clamp(q,qmin_i,qmax_i)]^2
E = sum_i [chi_i*q_i + H_ii*q_i^2/2 + penalty_i(q_i)]
    + sum_i<j K_ij(r_ij)*q_i*q_j
```

Kernel energy and its first two radial derivatives vanish at the cutoff.
Native forces analytically differentiate this reported energy. Stable
small-argument series evaluate `erf(alpha*r)/r` and its derivatives;
alpha may be zero. Self-corrected atomic hardness must be positive.
Overlapping shifted centers are rejected. `energy_scale` scales energy,
force and work without changing the charge minimum.

**Charge bounds are soft penalties.** Charges can exceed qmin or qmax
when minimizing the full energy; they are not clipped. Nonzero total
charge can also require values outside the nominal intervals. Both the
penalty energy and its charge derivative are continuous at each bound.

Default units are eV, Angstrom and elementary charge, with Coulomb
coupling `14.399645`, matching the reference metal-unit constant. No
mass or temperature conversion is automatic. With ps time units,
multiply amu by `1.0364269e-4` for native masses; temperature is in
energy units, and pressure in eV/Angstrom^3 (`1602176.5` bar per native
pressure unit). Check timestep sensitivity for the material and fit.

## Nonlinear charge response and execution

`solve(state)` minimizes the complete reported energy at fixed
`sum(q)=total_charge`, including whichever penalty branches are active.
A projected Newton iteration solves each local quadratic system using
native charge conjugate gradients. A monotone line search along that
step uses the complete piecewise-quadratic directional derivative.
It can cross penalty boundaries without accepting a solution to an
obsolete branch. Every cycle recomputes the actual charge gradient
and its maximum projected residual. Nonconvergence raises an error.

`max_iterations` bounds each quadratic conjugate-gradient solve;
`max_cycles` bounds the outer nonlinear response. `CTIPSolution` contains
charges, total inner iterations, actual residual, chemical potential
and outer cycles. A cached solution already within charge/residual
tolerances is retained exactly, with zero iterations/cycles. Small
systems check the full constrained base Hessian; larger systems check
encountered curvature. This is not a complete large-system spectral
certificate for arbitrary unstable coefficients.

`particles` can select scalar particle IDs or array/run-file row indices.
Other supplied charges stay fixed and contribute to the selected sites'
electrostatic potential. `total_charge` applies to the selected group.
`equilibrate_charges=False` holds all supplied charges fixed while
retaining their self/penalty/pair energy and forces.

Scalar and NumPy minimization/dynamics, NVE, NVT, all four native pressure
modes and protocols carry charges. Checkpoints retain exact continuations.
This complete electrostatic energy composes with charge-independent terms;
additional charge-dependent potentials are rejected.

Open boundaries, independently periodic axes and restricted triclinic
cells use one nearest image per pair. The cutoff must fit within half
each periodic face spacing. Long-range charge solvers, multiple periodic
images, external-field charge coupling and distributed force kernels
remain outside this implementation's scope. The
[charge dynamics wrapper](dynamic-charge-families.md) advances this
complete energy through soft-bound crossings without clipping charges.

## Reference conventions and validation

Native radial functions use the standard-library erf/erfc. LAMMPS CTIP
uses a five-coefficient erfc approximation in its energy, while its force
formula substitutes that approximation into the analytic exact-erfc
derivative. The benchmark records raw differences and computes the
specific polynomial-erfc energy, force and work offsets separately.
It does not change source code or hide these differences in tolerances.

There is also a cutoff convention difference in `fix qeq/ctip`: it stores
cutoff erfc divided by rc, then divides that stored quantity again when
forming the pair shifts, unlike `pair_style coul/ctip`. Native charges
minimize the actual reported pair energy. The benchmark retains raw
charge-fix differences and the resulting native energy decrease. It
independently reconstructs the charge minimum from corrected reference
**pair energies** sampled within unpenalized intervals. Thus the native
minimum does not rely on assuming the reference charge fix matches its
pair-energy minimum.

Independent analytic dimers test outside-bound minima from several initial
guesses. An exhaustive enumeration of all 81 branch assignments in a
four-type system checks the nonlinear solution. Tests also check Cartesian
and six strain derivatives, active penalties, nonzero total charge, fixed
external charges, smooth cutoff limits, minimization, scaling, unstable
stationary points, convergence failures, scalar/array agreement and exact
continuation in every native ensemble. The material benchmark includes
fixed charges inside/outside/at bounds, damping variations, short
NVE/NVT/triclinic NPT with EAM/FS, a declared synthetic narrow-bound
solver case, and the full supplied 1,728-atom NiO crystal.
[Measurements and reproduction](../benchmarks/results/ctip-materials/README.md).

Both `doc/src/pair_coul.rst` (CTIP section) and `doc/src/fix_qeq.rst`,
plus `src/EXTRA-PAIR/pair_coul_ctip.cpp`, `src/QEQ/fix_qeq_ctip.cpp`
and `src/ewald_const.h` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The material reference is Plummer, Tavenner, Mendelev, Wu and Lawson,
J. Chem. Phys. 162, 054709 (2025), as cited in the
[reference manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst).
