# Native dipolar rigid particles

`DipoleCut` implements charge-charge, charge-dipole and dipole-dipole
interactions, with analytic center forces, both torques and all nine
virial components. `DipoleField` adds a uniform electric field. Both
run inside the native scalar engine without NumPy; array snapshots,
thermostat chains, NPT and checkpoints use the optional arrays extra.

The [polar-fluid example](../examples/dipolar-fluid.json) reads an existing
ellipsoid system and combines Gay-Berne repulsion, dipolar interactions
and a uniform field under a full-body NVT thermostat:

```sh
matterweave --input examples/dipolar-fluid.json --body-temperature \
  --pressure --extended-energy --checkpoint polar.npz > polar.csv
matterweave --resume polar.npz --steps 100 --body-temperature \
  --pressure --extended-energy > continued.csv
```

## Moments and energies

```python
from matterweave import DipoleCut, DipoleField

pair = DipoleCut(cutoff=6., dipoles=[(1, 0., 0., .3), (2, .2, .1, .1)])
field = DipoleField(field=(.03, -.02, .01), dipoles=pair.dipoles)
```

Each `dipoles` row is `(type,mux,muy,muz)` in body coordinates, in the
same frame as the particle's semiaxes. Every active particle type requires
one row; zero moments are allowed. Laboratory moments are
`mu=R(quaternion)*mu_body`. `pair.space_dipoles(state_or_frame)` exposes
them for analysis. Quaternions have `(w,x,y,z)` order, rotating body into
space. A dipole moves with that orientation; its magnitude and body
components remain fixed. Moments are explicit model parameters rather
than inferred from coordinates or charges.

Supply `semiaxes`, `quaternions` and `angular_momenta` through the existing
rigid-body API or ellipsoid system import. For a spherical dipolar body,
use three equal semiaxes. The separate `radii`/`angular_velocities` API
has no stored orientation and is not accepted by these two models.
Moments are currently constant within each particle type; a LAMMPS
`atom_style dipole` or hybrid dipole data file is not imported directly.

For `r=x_i-x_j`, `r=|r|`, moments `p_i,p_j` and charges `q_i,q_j`:

```text
U_qq = q_i*q_j/r
U_qp = (q_i*(p_j.r) - q_j*(p_i.r))/r^3
U_pp = (p_i.p_j)/r^3 - 3*(p_i.r)*(p_j.r)/r^5
```

The pair energy is `(U_qq+U_qp+U_pp)/dielectric`. The electrostatic
conversion constant is one; no unit conversion is automatic. Forces and
torques differentiate this energy exactly. Torques are not opposite, but
their sum cancels the pair's orbital torque. All terms have a single bare,
unshifted center cutoff. Triclinic and partially periodic cells use the
existing minimum-image rules; cutoff must fit within half each periodic
face spacing. Noninteracting zero-moment/zero-charge overlaps contribute
zero, while overlapping active electrostatic centers are rejected.

There is no LJ term inside `DipoleCut`. Compose a native Lennard-Jones or
Gay-Berne model for short-range repulsion when needed. With
`include_charge_charge=False`, only `U_qq` is removed; mixed charge-dipole
and dipole-dipole interactions remain. This allows composition with a
separate native charge solver, using a consistent dielectric if desired.
For long-range dipolar interactions use [DipoleEwald](dipole-ewald.md).
For a smooth truncated model use [DipoleShiftedForce](dipole-shifted.md),
with its distinct charge, mixed and pure-dipole switches.
Coulomb `special_bonds`
weights scale all pair energies, forces and both torques once; LJ weights
do not scale this model.

## Field, pressure and continuation

A uniform field gives `F_i=q_i*E`, `tau_i=mu_i cross E`, and energy
`-mu_i.E-q_i*x_i.E`, with unwrapped coordinates. Field values are the
actual field, without the pair dielectric factor. Optional `particles`
selects State IDs or zero-based array rows. Supply matching moment rows
for pair and field terms when describing the same electric dipole.

`virial_mode="none"` excludes external loading from mechanical pressure
by default. `"position"` includes `W_ab=sum x_a*F_b`. Use the latter for
conservative NPT work when an external field acts on nonzero charges.
The orientation energy is independent of cell volume at fixed quaternion.
As for other noncentral forces, evaluation retains lower shear moments
`W_yx,W_zx,W_zy`; the native shear barostat uses them consistently with
the derivative of coordinate work.

NVE, NVT chains/ramps, rotational Langevin and all four native NPT modes
reuse existing rigid-body integration. Checkpoints embed the moment
parameters and field settings, plus the actual force/torque cache;
continuation is exact and no new archive version is needed. Dumps retain
orientation and angular momentum, from which moments can be reconstructed.
Protocol stages and body-temperature reporting work through the same API.

Charge equilibration with these charge-dependent terms is rejected:
the existing QEq minimum does not include dipolar or external-field
contributions. [Direct long-range dipolar Ewald](dipole-ewald.md) is available;
dipolar FFT PPPM, induced/polarizable moments,
per-particle moment overrides, field gradients and orientation minimization
remain unsupported.

## Validation and reference conventions

[Measurements and reproduction](../benchmarks/results/dipoles/README.md)
cover charged/pure dipolar mixtures, dielectric scaling, composition
without the charge-charge term, uniform/selected fields, NVT and NPT.
Matched spherical-body trajectories use LAMMPS
`nve/sphere update dipole/dlm`. Its dipole-based frame differs from the
native quaternion principal-axis splitting at finite timestep; moment and
energy differences decrease at second order. A separate same-state
triaxial check compares force, torque and potential energy without
assuming spherical moments of inertia.

The reference `fix efield` tallies off-diagonal field moments as
`F_a*x_b`, while its pair tally and the native convention use `x_a*F_b`.
The benchmark preserves raw pressure differences and additionally compares
one consistently ordered tensor. Diagonal pressure and isotropic cell
dynamics are unchanged by this reporting conversion. The reference
KOKKOS field implementation has the same transpose convention.

Independent tests differentiate every Cartesian force, orientation
torque and all nine cell-work components. They also check aligned pair
energies, charge-only/mixed limits, angular-momentum balance, rotation
covariance, special weights, periodic images, second-order NVE/NVT/NPT
energy convergence, time reversal, malformed inputs and exact restart
across every supported ensemble.

Manuals and implementations consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

- [Dipolar pair styles](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst), `src/DIPOLE/pair_lj_cut_dipole_cut.cpp`.
- [Uniform electric field](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_efield.rst), `src/fix_efield.cpp`.
- [Sphere dipole integration](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve_sphere.rst), `src/fix_nve_sphere.cpp`, `src/fix_nh_sphere.cpp`.
