# Native ACKS2 charge response

`ACKS2` (`acks2`) supplies a complete shielded electrostatic energy with
finite-range kinetic softness. Charges tend to zero as a fragment's
kinetic links disappear. `ReaxFF(charge_method="acks2")` uses the same
solver with the reactive force field's kinetic parameters and full
reactive energy. Neither requires LAMMPS at runtime.

```python
from matterweave import ACKS2, ReaxFF

charges = ACKS2(((1,3.,25.,1.,4.), (2,7.,28.,1.2,4.)),
                bond_softness=500., cutoff=8.)
reactive = ReaxFF.from_file("acks2_ff.water",
    type_elements=((1,"O"),(2,"H")), charge_method="acks2")
```

Coefficient rows are `(type,chi,eta,gamma,bcut)`. Hardness `eta` is already
**twice** the atomic hardness stored in a ReaxFF force field. Hardness
and shielding `gamma` must be positive. Atomic kinetic cutoff `bcut` and
bond softness must be nonnegative; `bcut` cannot exceed `cutoff`. A zero
kinetic cutoff or softness is allowed. Each particle needs a mapped type.

`ACKS2.from_file(path, **options)` reads a first record containing bond
softness, then one five-column coefficient record per type. `!` and `#`
start comments; Fortran `D` exponents are accepted. The corresponding
run-file model is:

```json
{"style":"acks2", "file":"acks2.params", "cutoff":8.0,
 "coupling":14.4, "tolerance":1e-11, "max_iterations":1000}
```

Supply inline `coefficients` and `bond_softness` instead of `file` if
desired. Paths are relative to the run file. Embedded specifications and
checkpoints retain all coefficients after deleting source files.

## Energy, equations and units

Let `H_ii=eta_i`, `H_ij=coupling*T(r)/shield(r)`, with
`shield(r)=(r^3+(gamma_i*gamma_j)^(-3/2))^(1/3)`. For `r < cutoff`,
the reference seventh-order taper is
`T=(1-t)^4*(1+4*t+10*t^2+20*t^3)`,
`t=(r-taper_start)/(cutoff-taper_start)`. It is evaluated as a polynomial
also below a nonzero `taper_start`, following the reference convention.

For `r < b_ij=(bcut_i+bcut_j)/2`, the kinetic weight is
`X_ij=bond_softness*(r/b_ij)^3*(1-r/b_ij)^6`; otherwise it is zero.
The positive graph Laplacian `L` has off-diagonal entries `-X_ij`
and diagonal entries `sum_j X_ij`. The energy before `energy_scale` is

```text
E(q,u) = chi.q + q.H.q/2 + q.u - sum_i<j X_ij*(u_i-u_j)^2/2
q = L.u
P*(chi + H.q + u) = 0
```

`P` removes the mean on each connected kinetic component. Each such
component is neutral; the auxiliary potential `u` has zero mean on it.
An isolated particle has zero charge and auxiliary potential. Coulomb
interactions still couple different neutral components. Their neutrality
is determined by kinetic connectivity, not permanent molecular bonds.
At exactly zero link weight the number of independent gauges changes.

The standalone defaults follow the reference charge equations: chi and
eta in eV, distances in Angstrom, charge in elementary-charge units,
coupling `14.4` eV Angstrom, softness in inverse eV, and energy in eV.
`energy_scale` scales all energies, forces and virials without changing
charges. The engine performs no implicit unit conversion.

For ReaxFF, self, auxiliary and kinetic energies are multiplied by
`23.02`, while pair Coulomb energy uses `332.06371` in kcal/mol units.
Native variational charge equations therefore use coupling
`332.06371/23.02`. The reference charge fix uses the separately rounded
`14.4`. Default reference charges consequently differ slightly from the
minimum of the reported energy. The benchmark validates unmodified
reference charges using standalone coupling `14.4`, then tests full
variational trajectories against an isolated reference build with only
that solver constant aligned. Both comparisons and the exact patch are
published in the [benchmark report](../benchmarks/results/acks2-materials/README.md).

Geometry derivatives hold converged `q,u` fixed: their stationary response
contributes zero. Analytic radial forces include the kinetic term
`+X'(r)*(u_i-u_j)^2/2` as well as shielded Coulomb forces. All six global
virials use the same pair displacements. ReaxFF adds these terms to its
complete reactive forces. Fixed-charge ReaxFF ACKS2 still solves `L.u=q`
and includes the corresponding auxiliary energy and force.

## Solver and execution

The standard-library solver applies sparse neighbor matrices directly.
Restarted right-preconditioned GMRES solves `P*(I+H*L)*u=-P*chi`,
with at most 40 Krylov vectors per restart. Avoiding multiplication by
`L` preserves conditioning when links become extremely weak during
dissociation. Two orthogonalization passes and recomputed residuals
prevent false convergence. Charges are neutralized using a strongly
connected anchor within each component. A saved solution already within
tolerance is retained exactly. Fixed-charge auxiliary response uses
projected preconditioned conjugate gradients.

`solve(state)` returns `ACKS2Solution(charges,iterations,residual,
chemical_potential,potentials)`. `potentials` contains zero-mean auxiliary
values. `residual` is the largest `abs((L.u-q)_i)/L_ii` on nonisolated
sites. `chemical_potential` is the mean `chi+H.q` over included sites;
individual disconnected components can have different means.
`effective_potentials(state)` returns the equilibrated potentials.
`evaluate_equilibrated` instead uses the supplied neutral charges.
Nonconvergence and nonfinite results raise errors.

For at most 64 included sites the solver checks positive constrained
curvature. It first tries the sufficient positive-charge-Hessian test,
then checks `L*H*L+L` with one gauge removed per kinetic component.
If ordinary arithmetic cannot resolve tiny links, an adaptive-precision
Decimal factorization checks the structured quadratic form. Larger
systems check curvature along encountered vectors; this is not a full
spectral certificate for an arbitrary unstable parameterization.

Scalar and NumPy minimization/dynamics, NVE, NVT, all four native NPT
modes and protocols carry the equilibrated charges. This complete charge
energy composes with charge-independent models. Additional charge-dependent
models are rejected because they change its charge equations.

Open boundaries, independently periodic directions and restricted
triclinic cells use one nearest image per pair. The Coulomb cutoff must
fit within half every periodic face spacing. Selected subsets, charged
kinetic components, electric-field charge coupling, long-range Coulomb
solvers, MPI force decomposition and GPU kernels are outside this model's
current scope. ReaxFF null types retain excluded charges independently.

## Validation and references

Independent analytic dimers test the minimum energy, forces and neutral
dissociation. A dense augmented solve checks a four-site system. Tests
include links below `1e-40`, a 66-site weakly connected graph, Cartesian
and strain derivatives, fixed-charge auxiliary response, zero-residual
saddles, failure reporting, minimization and exact continuation in every
native ensemble. The reproducible benchmark includes stretched water,
NVE/NVT/triclinic NPT and a full 3,000-atom imported liquid-water system.
[Results, numerical conventions and reproduction](../benchmarks/results/acks2-materials/README.md).

Both `doc/src/fix_acks2_reaxff.rst` and
`src/REAXFF/{fix_acks2_reaxff,fix_qeq_reaxff,reaxff_nonbonded,pair_reaxff}.cpp`
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026). The reference manual cites Verstraelen, Ayers, Speybroeck
and Waroquier, J. Chem. Phys. 138, 074108 (2013), and O'Hearn, Alperen
and Aktulga, SIAM J. Sci. Comput. 42(1), C1-C22 (2020).
[Reference manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_acks2_reaxff.rst).
