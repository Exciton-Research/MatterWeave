# Charge equilibration with Ewald and PPPM

The [charge dynamics wrapper](dynamic-charge-families.md) can also advance
finite-inertia charges against this complete lattice energy, retaining
backgrounds, slabs, images, exclusions and permanent body moments.

`LongRangeQEq` (`qeq_long_range`) minimizes the complete atomic-plus-periodic
electrostatic energy. Its charges are self-consistent with the Ewald or
analytic PPPM interaction that supplies its energy, forces and pressure.
It supports triclinic cells, selected active particles with fixed outside
charges, prescribed active-group charge, molecular exclusions, primitive
cell image sums, neutralizing backgrounds and charge-only open-z slabs.

```python
from matterweave import Ewald, LongRangeQEq

potential = LongRangeQEq(((1,1.,10.),(2,2.,12.)),
                        Ewald(cutoff=3.5, alpha=.7, kmax=10),
                        tolerance=1e-12)
```

```json
{"style":"qeq_long_range", "coefficients":[[1,1,10],[2,2,12]],
 "electrostatics":{"style":"pppm", "cutoff":3.5, "alpha":0.7,
                   "mesh":[32,32,48], "order":8},
 "total_charge":0, "tolerance":1e-12, "max_iterations":200}
```

The illustrative reduced-unit coefficients are type, electronegativity
and hardness. Supply a physical parameter set appropriate for the system.
The model also reads the ordinary native point-QEq parameter file through
`file` in JSON or `LongRangeQEq.from_file`. File coefficients and the nested
electrostatic model are embedded in checkpoints and protocol specifications.

## Variational energy and response

The minimized energy is

```text
U(q,x,h) = sum_i [chi_i*q_i + eta_i*q_i^2/2] + U_electrostatics(q,x,h)
sum_active q_i = total_charge
gradient_i = chi_i + eta_i*q_i + phi_i
phi_i = d U_electrostatics / d q_i
```

The linear response includes damped real pairs, reciprocal modes or mesh
assignment, self terms, the uniform background, molecular bare corrections
and any slab moment terms. It is prepared for the current positions/cell
and applied to trial charge vectors without inventing a separately fitted
short-range charge kernel. Charge response is checked against energy
derivatives and matrix symmetry. Once stationarity holds, physical forces
and affine work use the electrostatic derivatives at those charges; no
charge-response force is omitted by this variational treatment.

The projected, diagonally preconditioned conjugate-gradient solve enforces
the active total and equalizes active chemical potentials. IDs outside
`particles` stay fixed and still contribute electrostatic fields and atomic
energy. A saved converged solution is retained exactly. For up to 64 active
sites, the entire constrained Hessian is checked for positive curvature,
including when zero incoming charges happen to have zero residual at an
unstable stationary point. Larger systems check encountered curvature,
without claiming a full spectral stability certificate. Nonconvergence
raises an error before publishing a completed frame.

`electrostatics` accepts charge or permanent-dipole `Ewald`/analytic `PPPM`, or
`PeriodicImages(Ewald/PPPM)`. All-image sums include the correct charge
derivative of self images and one primary molecular bare correction.
An open-z charge slab uses the nested solver's `slab_factor` and retains
the complete nonneutral slab response. Net charge requires that solver's
`neutralizing_background=True`, considering both active and fixed charges.
The default model is direct Ewald with its ordinary controls.

Top-level run-file `special_bonds` are inherited by the outer QEq model.
Choose either that topology or the nested model's topology; duplicates are
rejected. Other charge-dependent potentials are rejected because they would
change the charge minimum. Compose charge-independent bonds, LJ, walls or
metal interactions normally. Mesh `ik` forces are rejected here: analytic
forces retain the energy derivative of the same minimized mesh functional.
[Permanent-dipole coupling](polar-qeq.md) retains the complete mixed charge
potential, relaxed torque and slab response. Induced dipoles, reactive response,
extended charge dynamics and distributed QEq remain separate work.

## Validation and source conventions

The [benchmark](../benchmarks/results/longrange-qeq/README.md) reconstructs
LAMMPS's quadratic electrostatic charge Hessian from charge-basis energy
evaluations, then solves its constrained minimum independently with NumPy.
It uses unchanged source direct Ewald for both native solver comparisons.
Source's generic `fix qeq/point` uses a short-range matrix and is not
misrepresented as a self-consistent long-range reference. No energy offset
is fitted; atomic self energy is explicitly included in comparisons.

Sixteen reference cases cover full and selected charge groups, fixed
outside charges, net backgrounds, molecular weights, triclinic periodic
cells and open-z slabs. Twelve NVE/NVT/xy-pressure trajectories restart
exactly and show timestep convergence. Independent tests recover the
charge minimum of a CsCl lattice using its analytic Madelung energy,
differentiate relaxed energy with respect to positions and allowed affine
cell changes, check response symmetry, mesh convergence, unstable minima,
nonconvergence and continuation after deleting both JSON and coefficient
files. The real/reciprocal reference implementation is intended for
validation and moderate systems; these results do not establish MPI or
large-scale performance.

Manual/source references consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
[`fix_qeq.rst`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_qeq.rst),
`kspace_style.rst`, `kspace_modify.rst`; `src/QEQ/fix_qeq.cpp` and
`fix_qeq_point.cpp` (atomic coefficients, group constraint and short-range
matrix), `src/KSPACE/ewald.cpp` and `pppm.cpp` (periodic/self/background
energies), and `src/KSPACE/pair_coul_long.cpp` (real forces and exclusions).
Native variational long-range coupling extends beyond the source point-QEq
fix's documented short-range matrix.
