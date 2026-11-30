# Net-charged permanent-dipole slabs

`DipoleEwald` and `DipolePPPM` support net charge in open-z slabs when
`neutralizing_background=True` is explicit. The physical cell remains
periodic in x/y, optionally with xy tilt, and `slab_factor` inserts vacuum
only for the reciprocal calculation. Ordinary neutral slabs retain their
existing calculation order and continuation.

For a charge density made of point charges and permanent point dipoles,
the first and second moments along the slab normal are

```text
Q = sum(q_i)
M = sum(q_i*z_i + mu_iz)
S = sum(q_i*z_i^2 + 2*z_i*mu_iz)
c = 2*pi/(V_extended*dielectric)
U_slab = c*(M^2 - Q*S - Q^2*L_extended^2/12)
F_iz_slab = -2*c*[q_i*M - Q*(q_i*z_i+mu_iz)]
field_iz_slab = -2*c*(M-Q*z_i)
torque_i_slab = mu_i cross (0,0,field_iz_slab)
```

The intrinsic-dipole contribution to `S` is necessary. Keeping only the
charge-position second moment makes charged dipolar energy depend on the
coordinate origin and omits a force proportional to `Q*mu_iz`. The native
implementation includes that contribution and the position-dependent
field. Total center force vanishes under a common translation; the
orientation torque and mechanical work are energy derivatives.

These equations are the point-dipole limit of the nonneutral charge-slab
background correction. An independent finite representation places the
center charge at `r_i` and charges `+|mu|/(2*d)`, `-|mu|/(2*d)` at
`r_i +/- d*mu/|mu|`. Its first two slab moments give the equations above
without discarding a required density moment. This derivation is a native
extension; it is not claimed to be an implemented source Ewald/disp option.
The point-charge background correction follows Ballenegger, Arnold and
Cerda, J. Chem. Phys. 131, 094107 (2009), equations 29/30
([author paper](https://perso.utinam.cnrs.fr/~ballenegger/Papers/2009_Ballenegger_Simulations%20of%20non-neutral%20slab%20systems%20with%20long-range.pdf)).

Mixed-only calculations remove the complete charge-only correction,
retaining `c*(Pz^2+2*Mq*Pz-2*Q*sum(z_i*mu_iz))`. They recompose with a
separate charge solver. Background, dielectric and convergence controls
otherwise follow [the polar mesh API](polar-mesh.md).

At fixed permanent laboratory moments, the normal work differentiates
the position and dipole moments separately. Its continuation under a
co-deforming normal supplies upper shear terms
`Wxz=2*c*(M*Px-Q*sum(z_i*mu_ix))` and the analogous yz term, balancing
the field's total body torque. Supported simulation cells keep their
normal along Cartesian z and reject xz/yz tilt. Selected x/y pressure
control keeps physical z fixed; pressure uses physical volume. Geometric
slab approximation and vacuum/grid/reciprocal convergence requirements
remain unchanged.

## Validation and reference scope

[Recorded checks](../benchmarks/results/charged-dipole-slabs/README.md)
compare the completed native solver with unchanged source **fully periodic**
Ewald in the vacuum-extended cell plus the independent finite-charge slab
correction. The reference does not pretend that source Ewald/disp accepts
charged dipolar slabs: its `slabcorr()` rejects that configuration. Source
PPPM/dipole's charged formula omits the intrinsic second moment and is not
used as a conservative oracle.

Eight cases cover positive/negative total charge, xy tilt, dielectric
scaling and direct/mesh solvers. Six NVE/NVT/xy-pressure trajectories
restart exactly and converge in timestep. Tests differentiate charged
forces, torques and allowed cell work, verify translation invariance,
antisymmetric work/torque balance, mixed-only composition and ik total
force, and reproduce the correction through finite point-charge clusters.

Source references consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026):
`doc/src/kspace_modify.rst`, `kspace_style.rst`, `pair_dipole.rst`,
`src/KSPACE/ewald_disp.cpp` and `pppm_dipole.cpp` (`slabcorr`), together
with the cited primary nonneutral charge-slab treatment.
