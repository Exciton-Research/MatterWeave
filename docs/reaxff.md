# Native ReaxFF reactive systems

`ReaxFF` (`reaxff`) reads conventional ReaxFF force fields and computes
reactive energies, analytic Cartesian forces, global configurational
virials and self-consistent charges inside MatterWeave. No permanent bond
list or LAMMPS runtime is required. Atom types map explicitly to elements
in the supplied force field; coordinates alone do not assign chemistry.

```python
from matterweave import ReaxFF

material = ReaxFF.from_file("ffield.reax.cho",
    type_elements=((1,"C"),(2,"H"),(3,"O")),
    tolerance=1e-11, max_iterations=500)
```

```json
{"style":"reaxff", "file":"ffield.reax.cho",
 "type_elements":[[1,"C"],[2,"H"],[3,"O"]],
 "tolerance":1e-11, "max_iterations":500}
```

Paths are relative to the run file. Optional `control_file` reads the
physical `nbrhood_cutoff`, `hbond_cutoff`, `thb_cutoff`, `thb_cutoff_sq` and
`bond_graph_cutoff` controls. Explicit options override the control file.
Other recognized reference controls for simulation scheduling, output,
neighbor storage and charge-solver settings are inactive: use the native
run and solver settings instead. `tabulate_long_range` is accepted but
native radial functions are evaluated directly without interpolation.
Unknown controls are rejected. Use `lgvdw=True` for the extra atomic and
off-diagonal records in low-gradient dispersion force fields.

The default atom-type mapping follows the force field's element order.
Multiple types can map to the same element. `null` or `"NULL"` excludes a
type from all ReaxFF interactions and from charge equilibration. Excluded
charges remain unchanged and do not enter `total_charge`. Unmapped types
and overlapping included atoms are rejected. Supply masses explicitly,
including through the [LAMMPS data reader](system-import.md).

## Reactive energy and derivatives

The implementation includes sigma, pi and double-pi bond orders with
overcoordination and 1-3 corrections; bond dissociation and terminal-triple
corrections; lone pairs, overcoordination and undercoordination; valence
angles, penalty and three-body conjugation; torsion and four-body
conjugation; hydrogen bonds; shielded van der Waals interactions and inner
walls; optional low-gradient dispersion; shielded Coulomb interactions and
atomic charge self energy. Element-pair mixing, explicit off-diagonal
overrides, multiple angle records and wildcard torsions follow the source
force-field conventions. Stale records naming elements beyond the declared
atomic block are ignored, as in the reference reader; the raw records are
retained in the embedded specification.

Large interaction families use compensated energy sums, with the same
analytic partial derivatives. Completed evaluations release their
derivative graphs immediately, including diagnostic calculations.

The entire geometry-dependent energy is differentiated using native scalar
chain rules. Nonbonded radial terms supply closed-form radial derivatives.
The six virials include all coordination and many-body derivatives through
bond displacements. Forces do not use finite energy differences or an
external executable. The reference bond-order thresholds, near-collinear
angle derivative cap and rounded angle conversion constant are retained.
At thresholds and exactly singular geometries these branch conventions
can limit differentiability, as they do in the reference model.

`material.energy_components(state)` reports the thirteen energy families
for QEq, fifteen with ACKS2 (adding kinetic and charge-potential coupling),
or fourteen with QTPIE/relative-potential QEq (adding effective electronegativity).
`material.bond_orders(state)` reports `(id_i,id_j,total,sigma,pi,pi_pi)` for
corrected bonds above `bond_graph_cutoff` (default 0.3); an explicit
`cutoff=` changes reporting only. Reporting uses the original particle IDs.
`enobonds=False` omits isolated-atom lone-pair and undercoordination energy,
following the reference option.

## Charge equilibration and units

Charges minimize the complete reported electrostatic energy subject to
`sum(q)=total_charge` (default zero):

```text
E_charge = 23.02 * sum_i(chi_i*q_i + eta_i*q_i*q_i/2)
         + 332.06371 * sum_i<j(q_i*q_j*T(r)/(r^3+gamma_ij)^(1/3))
```

Atomic hardness `eta` is twice the value in the force-field file. The
shielding and seventh-order taper use its global parameters. The native
projected conjugate-gradient solver preserves total charge, checks the
residual and reports nonconvergence. Small systems also check constrained
charge stability; see [solver scope](charge-equilibration.md). At a
converged minimum no separate charge-response force is required. The
analytic heteronuclear two-site minimum and complete energy derivatives
are independent validation checks.

LAMMPS `fix qeq/reaxff` instead uses the separately rounded Coulomb constant
14.4 with its unscaled chi and eta. Since `332.06371/23.02` differs from
14.4, its default equilibrium does not exactly minimize the reported pair
energy. Native charges intentionally minimize the reported energy, so
default LAMMPS charges can differ slightly. For matched equilibrium
comparisons the benchmark supplies a separate reference QEq parameter file
with chi and eta multiplied by `14.4*23.02/332.06371`; it leaves the force
field and reported energy unchanged. Fixed-charge comparisons require no
such adjustment.

Set `charge_method="acks2"` for native [ACKS2 charge response](acks2.md).
It uses the force field's bond softness and atomic kinetic cutoffs,
prevents charge transfer between disconnected kinetic components and
includes both auxiliary energy terms and their geometry derivatives.
Every included kinetic component must be neutral; `total_charge` must be
zero. The default `charge_method="qeq"` retains the original solver.
ACKS2 also minimizes the reported energy, using `332.06371/23.02` in
its charge equations. The ACKS2 benchmark documents this distinction from
the reference's separately rounded solver constant and checks both conventions.

Set `charge_method="qtpie"` or `"qeq_relative"`, with
`gaussian_exponents=((type,alpha),...)` or `gaussian_file` in `from_file`,
for [Gaussian-overlap charge response](overlap-charges.md). Optional
`field=(Ex,Ey,Ez)` and `field_scale` set a uniform relative electric field.
Native energy includes effective electronegativity and its complete geometry
derivatives. These conservative energies/forces intentionally differ from
the reference pair model's absolute-chi energy plus charge-fix behavior;
see the linked equations and comparison conventions.

Set `equilibrate_charges=False` to use supplied charges without updating
them. This model already contains the complete charge energy; combining
it with another charge-dependent model is rejected. `solve(state)` returns
charges, iterations and residual (also auxiliary potentials for ACKS2).
Fixed-charge ACKS2 still solves its auxiliary equation and requires neutral
kinetic components. `energy_scale` multiplies every energy,
force and virial without changing the charge minimum.

Standard force fields use kcal/mol and Angstrom. With fs as the time unit,
masses must be in kcal/mol fs^2/Angstrom^2: multiply amu by
`48.88821291**2` for the reference real-unit convention. Set native bath
temperatures in energy units (`k_B=0.0019872067` kcal/mol/K). Pressure is in
kcal/mol/Angstrom^3 (`68568.415` atm per native unit). These conversions
must also be applied when importing a system; the force field does not
silently convert its masses or a run's units.

## Execution and validation

Scalar and NumPy dynamics, minimization, NVT, pressure control and exact
checkpoint continuation use the ordinary native engine interfaces. All
coefficients and controls are embedded in JSON and checkpoint settings;
restart works after deleting the source force-field and control files.
The scalar model requires only the Python standard library.

Open boundaries and independently periodic orthorhombic or restricted
triclinic cells are supported. The global nonbonded cutoff must fit within
half each periodic face spacing. One nearest image per pair is used;
multiple images of the same atom are not summed. As in the reference far
neighbor construction, bond and hydrogen-bond searches are restricted to
this nonbonded neighborhood. The default bond and hydrogen-bond radii are
5 and 7.5 Angstrom, respectively. Replicate small cells before using a
longer periodic cutoff.

This is a single-process reference implementation. Close coordination and
four-body interactions determine derivative-graph memory and runtime.
It does not provide extended charge dynamics, spatially varying fields,
external-field charge coupling for the QEq/ACKS2 modes, ReaxFF species-analysis
fixes, MPI force decomposition or accelerator kernels.
[COMB](comb.md) is available as a separate reactive model.
[Reactive polarization](reactive-polarization.md) adds joint charge/dipole
response and ordinary uniform fields to supported ReaxFF charge energies.
Additional machine-learned reactive model formats remain separate work.

The [reproducible benchmark](../benchmarks/reaxff_materials.py) reads all
eleven supplied conventional/low-gradient force fields, compares fixed and
equilibrated molecular energies/forces/stress, exercises NVE/NVT/triclinic
NPT, imports supplied material data files, checks the independent charge
minimum and energy derivatives, and continues checkpoints exactly.
[Results and reproduction](../benchmarks/results/reaxff-materials/README.md).
The separate [ACKS2 benchmark](../benchmarks/results/acks2-materials/README.md)
includes dissociation, short water trajectories and the full supplied
3,000-atom liquid water configuration.
Unit tests additionally check all Cartesian and six strain derivatives,
nonzero conjugation/penalty/hydrogen-bond terms, charged systems, null types,
solver reuse, scalar/array agreement, minimization and missing-source-file
restart. Agreement on these cases does not establish a force field's
physical accuracy for arbitrary systems.

Both `doc/src/pair_reaxff.rst` and `doc/src/fix_qeq_reaxff.rst`, and
`src/REAXFF/{reaxff_ffield,reaxff_bond_orders,reaxff_bonds,reaxff_multi_body,
reaxff_valence_angles,reaxff_torsion_angles,reaxff_hydrogen_bonds,
reaxff_nonbonded,reaxff_init_md,reaxff_control,fix_qeq_reaxff,pair_reaxff}.cpp`
and the associated parameter/constant headers were consulted at LAMMPS
revision `06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The primary method references are van Duin et al., J. Phys. Chem. A 105,
9396 (2001), Chenoweth et al., J. Phys. Chem. A 112, 1040 (2008),
and Aktulga et al., Parallel Computing 38, 245 (2012), as cited in the
[reference manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_reaxff.rst).
