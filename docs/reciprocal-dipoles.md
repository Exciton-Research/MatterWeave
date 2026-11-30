# Reciprocal charge and dipole contributions

ReciprocalDipoleEwald and ReciprocalDipolePPPM evaluate permanent charge and
body-dipole Fourier/mesh contributions, self energies, optional background
and slab terms, without real-space multipole pairs. They return center
forces, body torques and the complete nine-component mechanical virial.

```python
from matterweave import ReciprocalDipoleEwald, ReciprocalDipolePPPM

moments = ((1,.2,.3,.4), (2,.3,-.1,.2))
direct = ReciprocalDipoleEwald(2.5, moments, alpha=.6, kmax=12)
mesh = ReciprocalDipolePPPM(2.5, moments, alpha=.6, mesh=(32,32,32),
                           order=7, differentiation='analytic')
```

These are partial electrostatic models for inspecting reciprocal terms and
matching zero/coul configurations. Their results depend on the splitting
parameter alpha. DipoleEwald and DipolePPPM retain their complete
real-plus-reciprocal conventions.

## Energy, moments and work

State must include finite ellipsoid semiaxes and body quaternions. Equal
semiaxes represent spheres. Each dipoles row gives a particle type followed
by its three permanent body-frame moment components. The existing native
body rotation maps them into laboratory moments mu_i. All state types need
a moment row, including zero moments.

For direct summation, use the charge/moment structure factor

    S(k) = sum_i (q_i + i*k.mu_i) * exp(i*k.x_i)
    U_fourier = 2*pi/(V*d) * sum(k != 0,
                 exp(-k**2/(4*alpha**2)) * |S(k)|**2 / k**2)
    U_dipole_self = -2*alpha**3/(3*sqrt(pi)*d) * sum_i |mu_i|**2

Here d is dielectric. Charge self and neutralizing-background terms follow
[reciprocal-only charge electrostatics](reciprocal-only.md). The finite
Fourier sum uses the declared cubic integer range. The mesh class uses the
existing native [polar FFT](polar-mesh.md) discretization. Both moment and
charge self energies remain in reported potential energy.

include_charge_charge=False removes the complete charge-only Fourier/mesh,
self, background and slab contribution. Charge-dipole coupling and the
pure-dipole contribution remain. A separately configured ReciprocalEwald or
ReciprocalPPPM with matching parameters recomposes the complete reciprocal
charge/dipole energy and force. Nonneutral states require explicit
neutralizing_background=True, following the underlying native solver.

No real screened multipole pairs or bare molecular corrections are formed.
The cutoff setting is retained and validated but does not change output at
fixed alpha and reciprocal resolution. special_bonds is rejected on these
classes; a separate ZeroPair can retain a neighbor exclusion graph. Induced
response and complete charge-equilibration kernels keep their existing
supported full-energy models.

Body torques follow orientation derivatives of the energy. Laboratory
moments remain fixed under physical cell strain. Consequently the mechanical
virial can be nonsymmetric: virial stores xx, yy, zz, xy, xz, yz, and
virial_lower stores yx, zx, zy. The difference between upper and lower shear
terms balances total intrinsic body torque. Finite differences of arbitrary
cell strains rotate coordinates and body frames together when expressing
the resulting cell in the native restricted form. Treating this tensor as
symmetric gives the wrong shear-work comparison.

## Geometry, solver modes and continuation

The existing periodic and [dipolar slab](polar-mesh.md) conventions apply.
Charged slabs include the complete intrinsic second density moment described
in [charged dipolar slabs](charged-dipole-slabs.md). That energy contains

    U_slab = 2*pi/(V_extended*d) *
       [(sum(q_i*z_i+mu_iz))**2
        - Q*sum(q_i*z_i*z_i+2*z_i*mu_iz) - Q*Q*H_extended**2/12]

The charge-only part is removed in mixed-only mode. Forces, torques and cell
work differentiate the same term. Slabs are periodic in x/y and open in z,
allow only xy tilt and require particles within physical z bounds.

Direct evaluation uses the standard library. Mesh evaluation needs NumPy.
Analytic differentiation gives energy-gradient center forces and body torques;
ik differentiation preserves total center force to roundoff. Native tilted
cells and analytic mesh mode extend the consulted source dipole solvers.
Cutoff-square and splitting range guards, finite moment contractions and
resolution controls remain those of the underlying full dipolar models.
Coincident opposite charges and moments are valid here when their Fourier
densities cancel: the finite self terms remain without singular real pairs.

Native dynamics, body thermostatting, supported pressure control and staged
runs embed all moment, splitting, mesh, force-mode, dielectric, background
and slab settings in complete checkpoints. Position, velocity, orientation,
angular momentum, force and torque continuation does not require original
inputs. Source binary restart files are not imported.

See the [mesh input](../examples/reciprocal_dipoles.json),
[direct input](../examples/reciprocal_dipole_ewald.json), and
[body trajectory runner](../examples/reciprocal_dipoles.py). Run-file styles
are reciprocal_dipole_ewald and reciprocal_dipole_pppm. These examples
intentionally evaluate a partial electrostatic model.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[pair zero/coul](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_zero.rst),
[kspace_style](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst),
[pair_zero_coul.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/pair_zero_coul.cpp),
[ewald_dipole.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/ewald_dipole.cpp),
[pppm_dipole.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pppm_dipole.cpp), and the existing native
full multipole references. Source Ewald/dipole accepts pure dipoles and
rejects charges and tilted cells. Source PPPM/dipole includes charge-charge
and charge-dipole terms but rejects analytic differentiation and tilted
cells. Source comparisons use their supported configurations, not implicit
claims that those source modes accept the native extensions.

The [benchmark](../benchmarks/reciprocal_dipoles.py) and
[raw results](../benchmarks/results/reciprocal-dipoles/results.json) include
32 matched static zero/coul source controls across pure-dipole Ewald,
pure/mixed neutral/mixed charged PPPM, dielectric scaling, moment magnitude
and orientation. Source background cell work is corrected explicitly while
raw pressure differences are retained. Each configuration also produces a
separate native body trajectory and exact checkpoint continuation; these
trajectories are not presented as source trajectory comparisons.

Twenty-four independent screened-pair decompositions verify omitted energy,
forces, torques and all nine virials, along with exact cutoff invariance and
mixed/charge recomposition. Four 100-digit one-site shell controls include
charge and moment self energies. Eight independent derivative controls check
Cartesian forces, orientation torques and all nine periodic or four admitted
slab cell strains. Native NVE/NVT/NPT, coincident-density and deleted-input
protocol controls exercise complete translation/rotation continuation.
All sixty complete native checkpoint continuations are exact. Sixty-four
snapshots of the existing full dipolar solvers also remain byte exact after
extracting the real-space hook.
