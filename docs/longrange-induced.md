# Ewald and FFT charge-polarization response

`InducedDipoles` and `PolarizableQEq` accept `DipoleEwald` and analytic
`DipolePPPM` kernels, as well as their allowed `PeriodicImages` wrappers.
They minimize the complete long-range functional, including screened real
pairs, reciprocal sums, dipole/charge self terms, charge background,
molecular corrections, slab terms and explicit image graphs.

```python
from matterweave import DipolePPPM, InducedDipoles, PolarizableQEq

kernel = DipolePPPM(3.5, ((1,0.,0.,0.),(2,0.,0.,0.)), alpha=.6,
    mesh=(32,32,32), order=8, differentiation='analytic')
polarization = InducedDipoles(((1,.1),(2,.1)), kernel)
potential = PolarizableQEq(((1,-.3,4.),(2,.3,5.)), polarization)
```

This example uses isotropic point particles. Permanent body moments and
anisotropic polarizabilities use the existing semiaxes/quaternion API.
For induction with fixed charges, supply only `polarization` as the
potential. The same [local self-energy and mutual minimum](induced-dipoles.md)
and [joint charge constraint](polarizable-qeq.md) conventions apply.
No additional force field is inferred from these synthetic parameters.

At fixed geometry, the implementation prepares exact linear electric
fields and charge potentials from the selected energy kernel. Real-space
dipole response uses `T_ab=b2*r_a*r_b-b1*delta_ab`; reciprocal phases or
FFT assignment stencils supply the remaining response. The dipole self
field is `4*alpha_ewald^3/(3*sqrt(pi)*dielectric)*mu`. Charge self and
background potentials remain part of joint QEq. The complete quadratic
is checked for a positive minimum, including zero-field stationary
points. Analytic response columns construct the dense Hessian without
energy differencing. Geometry, reciprocal/stencil data and dipole
factorizations are reused while applying charge directions.

FFT response differentiates the same cardinal B-spline energy used by
`DipolePPPM`. Its `analytic` force mode is required: `ik` forces are not
the energy gradient and are rejected for these variational models.
NumPy is needed only for FFT and array integration; direct Ewald and
the dense variational solves retain a standard-library runtime.
The dense solve remains a reference algorithm, without distributed or
accelerated polarization kernels. FFT also uses its configured grid
storage and transforms during response construction.

All active electrostatic centers must be distinct. Physical charges
must be neutral within the underlying Ewald tolerance, or the kernel
must enable `neutralizing_background=True`. For joint QEq this applies
to the selected charge total plus all fixed charges. Charge-direction
responses are internal linear maps; they do not substitute an arbitrary
nonneutral physical system for the constrained one. `include_charge_charge=False`
removes only bare charge-charge energy, retaining charge-dipole induction
and the corresponding charge-potential cross response.

`slab_factor` retains periodic x/y, open physical z and optional xy tilt.
Both neutral and nonneutral slabs include the complete first and second
charge-density moments. Induced moments enter the slab field and joint
charge potential, including the intrinsic-dipole second moment. Physical
z bounds, fixed slab normal and background requirements are those of the
underlying [charged slab kernel](charged-dipole-slabs.md). Slab models do
not combine with `PeriodicImages`. Otherwise primitive cells and
translated molecular corrections retain the full image-aware response.

Relaxed forces and body torques use the underlying kernel at the solved
moments and charges. The complete energy includes atomic charge and
polarization self-energies. All nine work components are retained; cell
derivatives act on the physical cell, reciprocal vectors, mesh influence
function and slab corrections. Uniform-field charge work uses the fixed
origin. Body axes and polarizabilities do not dilate. Point/body NVE,
NVT, supported NPT modes, minimization, protocols and exact checkpoints
use the ordinary interfaces. Serialized models embed the full kernel,
mesh, exclusions, group selection and response parameters.

Run files use the same nested `induced_dipoles` or `qeq_polarizable`
styles; [complete FFT example](../examples/longrange-polarization.json).
Electrostatic parameters and grids must use a consistent unit system and
be converged for the chosen configuration. Matching a truncated source
kernel is a functional check rather than a claim of absolute material
accuracy. Damping, reactive charge-dependent response and extended
charge/dipole dynamics remain separate model families.

The [benchmark](../benchmarks/longrange_induced.py) reconstructs complete
source Ewald quadratics, including molecular weights, neutral/charged
slabs and primitive cells. It retains raw differences and independently
adds the source real-space erfc approximation difference. FFT resolutions
then converge toward that corrected direct functional. Source neutral
dipolar slabs omit global slab work; their reported pressure difference
is preserved and the omitted work is checked separately through an
independent finite-charge representation. The source rejects nonneutral
dipolar slabs: those controls explicitly use source periodic Ewald in
the vacuum-extended cell plus that finite-charge slab correction, not a
direct charged-dipolar-slab run. Background and external-field pressure
conventions are recorded. Native energy refinement and exact continuation
cover direct/FFT, fixed/joint response and all three ensembles.
[Measurements and reproduction](../benchmarks/results/longrange-induced/README.md).

Tests independently check quadratic energy identities, every charge and
moment derivative, relaxed Cartesian/rotation/cell derivatives, charged
slabs, image graphs, neutrality, rejected `ik` mode and exact restart.
References consulted: local `doc/src/pair_dipole.rst`, `kspace_style.rst`,
`kspace_modify.rst`, `src/DIPOLE/pair_lj_cut_dipole_long.cpp`,
`src/KSPACE/ewald_dipole.cpp`, `ewald_disp.cpp`, `pppm_dipole.cpp` and the
native long-range energy implementations at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
