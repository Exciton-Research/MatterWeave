# Real-space screened electrostatic contributions

EwaldReal and DipoleEwaldReal evaluate the screened real-space charge and
permanent-multipole contributions without Fourier, self, background or slab
terms. They match the physical pair contribution of source coul/long or
lj/cut/dipole/long with kspace_style zero and explicit splitting.

```python
from matterweave import EwaldReal, DipoleEwaldReal

charge = EwaldReal(2.5, alpha=.6, dielectric=1.7)
polar = DipoleEwaldReal(2.5, ((1,.2,.3,.4),(2,.3,-.1,.2)),
                       alpha=.6, dielectric=1.7)
```

These are partial electrostatic models whose results depend on alpha.
Combining matching real and [reciprocal charge](reciprocal-only.md) or
[reciprocal multipole](reciprocal-dipoles.md) terms reconstructs the complete
native Ewald energy when required molecular corrections lie inside cutoff.
Ordinary Ewald, PPPM, DipoleEwald and DipolePPPM retain their complete-energy
conventions.

## Screened law and molecular corrections

The charge pair energy strictly inside cutoff is

    U_ij = q_i*q_j/d * [erfc(alpha*r) + w_ij - 1]/r

Here d is dielectric and w_ij is the Coulomb channel of SpecialBonds, or one
without a graph. The molecular correction subtracts the missing bare pair;
it does not multiply the screened interaction by w. Both screened and bare
correction contributions are confined to this pair cutoff, matching source
pair behavior. The full native Ewald solvers instead apply their documented
bare molecular corrections to the complete exclusion graph, including pairs
outside the real cutoff. To reconstruct those cases, add the needed explicit
outside-cutoff correction rather than assuming the two conventions coincide.

There is no cutoff energy shift or force shift. The potential has the same
hard cutoff convention as its source pair law; no impulsive cutoff force is
added. alpha is nonnegative, dielectric and cutoff are positive. At alpha=0,
the law becomes the weighted bare Coulomb or multipole interaction. No
neutrality requirement or background compensation is imposed on this finite
pair contribution.

DipoleEwaldReal uses type-mapped permanent body moments and the same body
quaternion conventions as DipoleCut. State therefore includes finite
ellipsoid semiaxes and orientations; equal semiaxes describe spheres.
Define radial kernels from the common corrected Green function b0:

    b0 = [erfc(alpha*r)+w-1]/r
    b1 = -b0'(r)/r
    b2 = -b1'(r)/r
    b3 = -b2'(r)/r

For delta=x_i-x_j, p_i=mu_i.delta and p_j=mu_j.delta,

    U_ij = [q_i*q_j*b0
            + (mu_i.mu_j + q_i*p_j - q_j*p_i)*b1 - p_i*p_j*b2]/d

include_charge_charge=False omits only the q_i*q_j channel; the pure-dipole
and charge-dipole terms remain. Center forces and body torques differentiate
the same energy. The complete tensor includes virial xx,yy,zz,xy,xz,yz and
virial_lower yx,zx,zy. These off-diagonal components can differ for permanent
laboratory moments, following the existing native multipole convention.

## Cancellation and finite limits

Small alpha*r uses normalized error-function series through the third radial
derivative. Dimensional powers and charge/moment contractions combine before
conversion to floating point. This retains finite forces when naive screened
and bare terms round to the same value. A bounded large-argument Gaussian
calculation retains finite dimensional tails even if the standalone erfc
value would underflow. Required final energies, forces, torques and virials
must remain finite and representable.

At fully corrected weight w=0, coincident centers have finite analytic
kernels:

    b0(0) = -2*alpha/sqrt(pi)
    b1(0) = -4*alpha**3/(3*sqrt(pi))
    b2(0) = -8*alpha**5/(5*sqrt(pi))
    b3(0) = -16*alpha**7/(7*sqrt(pi))

Native evaluates these limits, including finite mixed-charge/dipole center
forces and orientation torques. Coincident active centers with nonzero
weight retain a bare singularity and are rejected. Inactive charge or moment
pairs contribute zero without evaluating singular kernels.

Neighbor observation follows the native single minimum-image convention,
with cutoff at most half the shortest periodic face height. Open systems
and nonperiodic directions retain ordinary geometric separations. [Periodic
image sums](ewald-real-images.md) support primitive cells and self images.
search selects auto, all
or cell candidates. max_atoms and max_pairs default to one million. Existing
finite-body cutoff-square validation remains in DipoleEwaldReal.

## Input and continuation

```json
{"style": "ewald_real", "cutoff": 2.5, "alpha": 0.6,
 "dielectric": 1.7}
```

```json
{"style": "dipole_ewald_real", "cutoff": 2.5, "alpha": 0.6,
 "dipoles": [[1,0.2,0.3,0.4],[2,0.3,-0.1,0.2]]}
```

Top-level special_bonds attaches Coulomb weights and the native molecular
connection graph to either style. All settings are embedded in scalar/NumPy
runs, supported minimization, thermostats, pressure control, protocols and
native checkpoints. Charge, body orientation, angular momentum, force and
torque continuation does not require original input files. Complete
charge-equilibration and induced-response kernels retain their supported
full-energy models.

See the [point input](../examples/ewald_real.json),
[body input](../examples/dipole_ewald_real.json), and
[trajectory runner](../examples/ewald_real.py). These examples intentionally
use partial electrostatic energies.

## References and verification

Consulted at revision 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026):
[Coulomb pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_coul.rst),
[dipole pair manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_dipole.rst),
[kspace zero manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/kspace_style.rst),
[pair_coul_long.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KSPACE/pair_coul_long.cpp),
[pair_lj_cut_dipole_long.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/DIPOLE/pair_lj_cut_dipole_long.cpp),
and [kspace_zero.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/kspace_zero.cpp). Native uses library/series
error functions and analytic limits rather than the source polynomial
approximation and separately canceled singular terms.

The [benchmark](../benchmarks/ewald_real.py) and
[raw results](../benchmarks/results/ewald-real/results.json) include sixty
matched static source configurations, with explicit dummy kspace and fixed
splitting. Positive-weight body and zero/positive-weight charge controls
cross splitting, dielectric and cell choices. Separate native trajectories
verify complete continuation and are not claimed as source trajectories.
Forty-eight full/real/reciprocal partitions check complete energies, forces,
torques and virials. Twelve derivative controls check Cartesian forces,
body rotations and all nine mechanical work components. Independent limits
cover tiny arguments, a finite dimensional erfc tail, and coincident fully
corrected charges/moments. Native bath, pressure, drag and deleted-input
protocol controls complete 81 exact checkpoint continuations.

Two actual source audits isolate a dipolar energy discrepancy at zero
Coulomb weight. The consulted source lj/cut/dipole/long code applies nonzero
correction forces/torques but reports ecoul=0 because its energy branch
requires factor_coul>0. Perturbing the source configuration leaves that
reported energy zero while its force remains nonzero. Native reports the
energy of the same corrected Green function and satisfies force/orientation
energy derivatives. These affected source energies are recorded separately
from ordinary agreement controls.
