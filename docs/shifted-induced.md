# Shifted-force polarization

`InducedDipoles` and `PolarizableQEq` accept `DipoleShiftedForce`, including
typed cutoffs/scales, ordinary molecular weights and `PeriodicImages`
with translated exclusions. Charge, mixed and dipole response use the
same three switching polynomials as the underlying energy. Relaxation
therefore retains its zero energy and force at each pair cutoff.

```python
from matterweave import DipoleShiftedForce, InducedDipoles, PolarizableQEq

kernel = DipoleShiftedForce(3., ((1,0.,0.,0.),(2,0.,0.,0.)),
    coefficients=((1,2,2.8,.7),))
polarization = InducedDipoles(((1,.1),(2,.1)), kernel)
potential = PolarizableQEq(((1,-.3,2.),(2,.3,2.)), polarization)
```

For `t=r/rc < 1`, the energy switches are

```text
g2 = (1-t)^2
g3 = g2*(1+2*t)
g4 = g2*(1+2*t+3*t^2)
```

They multiply charge-charge, charge-dipole and dipole-dipole energy,
respectively. They all vanish outside the pair cutoff. The mutual
response tensor is the bare dipole tensor times `g4`; the charge field
uses `g3`. Joint charge potentials use `g2` and `g3`. Forces differentiate
the complete switched energy, including each switch's radial derivative.
The dense positivity checks, local self-energies, fixed groups and applied
field conventions remain those of the [mutual](induced-dipoles.md) and
[joint](polarizable-qeq.md) models. Body torques and all nine work
components include the relaxed response.

The typed coefficient table is preserved when solved site moments require
distinct internal labels. This includes repeated original species and a
primitive cell containing only an original type other than one. Ordinary
point particles retain three translational degrees of freedom; anisotropic
response and permanent body moments use the existing orientation API.
Run files and checkpoints use the ordinary nested `dipole_sf`
style and embed the complete coefficient table. No restart history is
required. NVE/NVT/NPT and protocol continuation retain the same interfaces.

For the neutral isotropic dimer with equal `alpha`, unit dielectric and
pair scale, define `c=g2/r`, `m=g3/r^2` and `d=2*g4/r^3`. For fixed charges
`(q,-q)`, both moments have magnitude `alpha*q*m/(1-alpha*d)`, and
`U=-q^2*(c+alpha*m^2/(1-alpha*d))`. With electronegativities `(-chi,+chi)`
and equal hardness `eta`, replace `q` by
`chi/(eta-c-alpha*m^2/(1-alpha*d))`; the joint minimum energy is
`-chi*q`. Beyond the cutoff, the induced moments vanish in zero applied
field, while joint atomic charge energy approaches `-chi^2/eta`.

Switching controls the cutoff; it supplies no short-distance Thole damping
or fitted polarizable force field. Close configurations can still lack a
stable minimum. The model rejects those configurations. Long-range
response uses the separate [Ewald/FFT kernels](longrange-induced.md).

The [benchmark](../benchmarks/shifted_induced.py) reconstructs six complete
source polarization quadratics and independently solves their minima.
Twenty matched source Lepton dimer trajectories cover fixed/joint response,
three ensembles and two explicit cutoff crossings. Source pair-energy
comparisons remove only the documented constant atomic asymptote.
Six body energy-refinement controls and all 26 exact continuations are
archived with the [measurements](../benchmarks/results/shifted-induced/README.md).
Tests cover analytic dimers, typed remapping, primitive images, every force,
body torque and work derivative, and pressure-coupled restart.

References consulted: local `doc/src/pair_dipole.rst`,
`src/DIPOLE/pair_lj_sf_dipole_sf.cpp`, and the native conservative shifted
dipole implementation at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Source fixed-dipole energies
provide the independent quadratic probes; source Lepton dynamics represent
the analytically eliminated dimer functional.
