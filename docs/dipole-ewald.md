# Periodic long-range charges and dipoles

`DipoleEwald` (`dipole_ewald`) computes the complete permanent
charge-charge, charge-dipole and dipole-dipole Ewald interaction in a
periodic cell. It includes analytic forces, body torques and all nine
configurational cell-work components. It runs inside MatterWeave using
only the standard library; it does not invoke LAMMPS or an FFT library.

```python
from matterweave import DipoleEwald

electrostatics = DipoleEwald(4.5, [(1,0.,0.,.3),(2,.2,.1,.1)],
                           alpha=.6, kmax=11)
```

```json
{"style":"dipole_ewald", "cutoff":4.5, "alpha":0.6, "kmax":11,
 "dipoles":[[1,0,0,0.3],[2,0.2,0.1,0.1]], "dielectric":1.0}
```

Moments are in body coordinates, with the same type mapping, quaternion
rotation, ellipsoid/sphere representation and units as
[truncated dipoles](dipoles.md). Every included type needs a moment row;
use a zero vector for a charge-only species. Charges live on the State or
run file. The electrostatic conversion constant is one; `dielectric`
divides every pair, reciprocal, self and background contribution. Add
Lennard-Jones or Gay-Berne terms separately for short-range repulsion.

## Ewald energy and convergence

Let `g(r)=erfc(alpha*r)/r`. The real-space energy of an unordered pair is
obtained by applying its charge and dipole derivatives to `g`. With
`b0=g`, `b1=-g'/r`, `b2=-b1'/r`, `b3=-b2'/r`, `r=x_i-x_j`, it is

```text
q_i*q_j*b0 + (mu_i.mu_j + q_i*mu_j.r - q_j*mu_i.r)*b1
           - (mu_i.r)*(mu_j.r)*b2
```

The force uses these four analytic radial kernels. Their derivatives
also give the electric fields and `mu cross field` body torques.

For each nonzero reciprocal vector `k`, the combined structure factor is

```text
S(k) = sum_i (q_i + i*k.mu_i)*exp(i*k.x_i)
E_recip = (2*pi/V) * sum_k exp(-k^2/(4*alpha^2))*|S(k)|^2/k^2
```

The code visits half of reciprocal space and doubles its contributions.
Keeping charge and moment correlations in one structure factor includes
the long-range mixed interaction. Self corrections are
`-alpha/sqrt(pi)*sum(q_i^2)` and
`-2*alpha^3/(3*sqrt(pi))*sum(mu_i^2)`, before dielectric division.
The external boundary is conducting (tin foil); there is no surface term.

`cutoff` truncates the damped real-space sum. `kmax` bounds each reciprocal
integer index independently in `[-kmax,kmax]`. `alpha` selects the
splitting; the defaults are 0.8 and 7 for alpha and kmax. These are
explicit convergence controls, not an automatic accuracy target. Check
energies, forces and torques against larger reciprocal bounds and suitable
real cutoffs on the intended cell; a larger physical box generally needs
more reciprocal indices at fixed alpha. The benchmark uses alpha 0.6 and
kmax 11 on a 12-Angstrom/reduced-length cell. The direct reciprocal cost
scales with particle count times the number of retained reciprocal vectors.

Cells must be fully periodic and orthorhombic or restricted triclinic.
In ordinary use the real cutoff fits within half every periodic face spacing, so one
nearest image is sufficient for the retained real sum. Real-space self
images lie outside that cutoff. The reciprocal sum includes the periodic
images and the dipolar self correction. This model does not implement
arbitrary partially periodic Ewald, a finite external dielectric,
induced moments or polarizable response. `slab_factor` additionally
supports neutral periodic-x/y, open-z slabs with xy tilt, combined
charge/moment fields and conservative normal work.
[Slab equations and the native FFT alternative](polar-mesh.md).

[PeriodicImages](longrange-images.md) extends the real sum beyond that
cell-size limit, including self-image energy, torque and cell work while
retaining primary-cell reciprocal/self/background corrections.

## Charges, exclusions and mechanical work

Nonneutral systems require `neutralizing_background=True`. The uniform
background adds `E_bg=-pi*Q^2/(2*alpha^2*V*dielectric)` and adds `E_bg` to
each diagonal virial, as required by the energy's volume derivative.
It contributes no force or body torque.

`include_charge_charge=False` removes the complete charge-charge
interaction, including its reciprocal, self and background energy. Mixed
and pure dipolar terms remain. These terms can be combined with a
separate `Ewald` or `PPPM` charge solver. Use consistent dielectrics and
check that solver's own convergence. The mixed-only calculation avoids
subtracting large charge-square energies to obtain a small dipolar result.
Charge equilibration is rejected because the existing QEq energy does
not include these moment-dependent electrostatic potentials.

Coulomb `SpecialBonds` weights scale all charge and moment interactions.
The long-range correction subtracts `(1-weight)` times the complete bare
nearest-image pair, even when its separation exceeds the real cutoff.
LJ special weights do not scale this model. State IDs define these pairs.
An explicit null per-interaction `special_bonds` setting inherits a
top-level run-file topology; a nonnull duplicate setting is rejected.

The reciprocal virial differentiates both the cell-dependent reciprocal
kernel and `k.mu`, keeping physical laboratory moments fixed under cell
strain. Omitting the latter derivative gives incorrect stresses. The
resulting tensor need not be symmetric. The engine retains its lower
shear components for conservative triclinic/nonhydrostatic pressure work;
the tensor's antisymmetric part balances the sum of the body torques.

Scalar and NumPy dynamics, NVT, rotational Langevin, all four native NPT
modes, protocols and exact checkpoint continuation use the existing rigid
body interfaces. Coefficients and both torque and force caches are embedded
in checkpoints. Direct charge and dipolar Ewald sums normalize their cell
arithmetic so restoring NumPy-valued box lengths preserves continuation.

## Validation and reference differences

The independent conducting cubic single-site dipole lattice has energy
`-2*pi*|mu|^2/(3*V)`. Tests recover this value, differentiate every Cartesian
force, orientation torque and all cell-work components, verify the
charge-only limit against direct charge Ewald, and check dielectric scaling,
neutralizing-background strain work, reciprocal convergence, exclusion
corrections, large-charge mixed-only linearity, lattice translations,
time reversal and second-order physical/extended-energy convergence.
Every supported ensemble continues exactly from checkpoints. The same
cell-type/restart audit includes both direct charge Ewald and FFT PPPM.

The [benchmark](../benchmarks/dipole_ewald.py) compares 27-body mixed,
pure dipolar, charge-only, nonneutral and triaxial configurations with
LAMMPS `lj/cut/dipole/long` plus `ewald/disp/dipole`. It includes NVE,
NVT, isotropic NPT, a composed charge solver, two timesteps, and exact
restart. [Recorded differences and reproduction](../benchmarks/results/dipole-ewald/README.md).

Native real-space kernels use `math.erfc`; the reference pair uses an
approximate erfc polynomial. Their small same-state differences remain
visible. Native rotation uses quaternion principal-axis splitting, while
the spherical reference trajectories use dipole DLM; their moment
difference decreases at second order. The reference isotropic MTK piston
correction uses its full translation/rotation temperature. The native
correction uses translational kinetic energy for coordinate-volume work,
so a small NPT cell offset persists at smaller timesteps. The benchmark
reports that offset rather than attributing it to force error.

In this reference revision, `ewald/disp` stores the negative background
virial in `virial_self` but subtracts it again in `compute_virial`.
Its background energy has the correct negative sign. Consequently its
charged-cell diagonal pressure differs by `-2*E_bg/V` from the energy
derivative. The benchmark records the raw pressure discrepancy and also
compares a tensor with this specific sign corrected. Native pressure is
checked independently against the energy derivative without that adjustment.

Both the [dipolar manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst)
and `doc/src/kspace_style.rst`, `fix_npt_sphere.rst`, and
`src/DIPOLE/pair_lj_cut_dipole_long.cpp`,
`src/KSPACE/{ewald_dipole,ewald_disp}.cpp`, `src/fix_nh.cpp` and
`src/fix_nh_sphere.cpp` were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The method reference is Toukmaji et al., J. Chem. Phys. 113, 10913 (2000),
as cited in the manual.
