# Integrated RE-squared ellipsoids

`RESquared` (`resquared`) implements the integrated attractive/repulsive
interaction between finite ellipsoidal bodies. Pair rows contain
`(type_i,type_j,Hamaker_A,sigma,cutoff)` and `well_depths` contains
`(type,epsilon_a,epsilon_b,epsilon_c)`. Every type pair is explicit; there
is no implicit mixing between integrated bodies.

```python
from matterweave import RESquared

potential = RESquared(((1,1,10.,.3,5.),), ((1,.8,1.2,.5),))
```

State semiaxes are the positive physical half-diameters. A type has one
shape; quaternions orient it in space. Equal positive semiaxes still define
an integrated spherical body. Three zero axes select the implemented
[point-LJ solvent branch](mixed-aspheres.md), including integrated mixed
body/point interactions. Points have no spin or rotational temperature
degrees of freedom. `cutoff_mode="energy_shift"` shifts only point/point LJ
energy. The illustrative coefficients above are not a fitted material model.

Writing `G_i=R_i*S_i^2*R_i^T`, the approximate contact distance is
`sqrt(2/(n.(G_i+G_j)^-1.n))`; surface separation is center distance minus
that contact distance. The source RE-squared shape factors `eta`, `chi`
enter the two contributions

```text
U_alpha = A/m_alpha * (sigma/h)^n_alpha
          * (1+o_alpha*eta*chi*sigma/h)
          * product_i product_a [axis_ia/(axis_ia+h/p_alpha)]
attractive: m=-36, n=0, o=3, p=2
repulsive:  m=2025, n=6, o=45/56, p=60^(1/3)
```

Positive relative well depths define `chi` directly, with the RE-squared
matrix convention rather than Gay-Berne's well exponents. Nonpositive
surface separation is rejected before evaluating a singular overlap.
Integrated anisotropic energy is unshifted at its finite center cutoff,
as in the source. Choose cutoffs and timesteps appropriate for that truncation.

Forces and laboratory torques use analytic reverse chain rules through
the contact, inverse shape/well tensors and determinant factors. They do
not use numerical differences. All nine center-work components are
retained. Pressure control uses the lower center virial required by its
affine generator, following the existing [ellipsoid convention](ellipsoids.md).
Native/source NPT trajectories can differ because source pressure assumes
a symmetric center virial and uses a different shear splitting.

Ordinary molecular weights and [explicit image graphs](lifted-image-exclusions.md)
are supported. `PeriodicImages(RESquared(...))` includes self energy,
both orientation torques and cell work with exactly zero center self force.
Scalar/NumPy dynamics, quaternion minimization, NVE/NVT/NPT, protocols
and exact checkpoint continuation use the existing body interfaces.

The [benchmark](../benchmarks/resquared.py) compares 15 unchanged source
trajectories covering triaxial, integrated spherical, monotype, primitive
and self-image cells under NVE/NVT/NPT. Same-state energy, forces and
torques agree to roundoff. Independent equal-sphere formulas check energy
and force; tests verify Cartesian/quaternion/cell gradients. Halving the
timestep reduces native NVE and extended NPT energy drift by four.
[Measurements and reproduction](../benchmarks/results/resquared/README.md).

The source [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_resquared.rst)
and [`pair_resquared.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ASPHERE/pair_resquared.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
The same approximate contact geometry and its high-aspect-ratio limitations
apply to the native model.
