# Point particles mixed with ellipsoids

Per-particle `semiaxes=(0,0,0)` selects a point particle alongside
positive-axis ellipsoids. Partial zeros and negative axes are rejected.
Points have zero principal inertia, spin velocity, angular momentum and
rotational kinetic energy. They receive translation forces and pressure
work, with no rotor or rotational temperature degrees of freedom.
Nonzero point spin or a model supplying a body torque on a point is
rejected. Dummy unit quaternions are retained for uniform array storage;
the point/solvent interactions do not depend on them.

Total mechanical degrees of freedom are `3*N + 3*N_body`. NVT/NPT chains,
extended energies and `kinetic_temperature(...,include_rotation=True)` use
that count. Free points retain their orientation and zero spin. Point/body
translation, rotating bodies, Langevin control, minimization, cell work,
protocols and exact checkpoints use the existing interfaces.
[Center-distance RATTLE constraints](finite-constraints.md) are supported
in fixed-cell dynamics and minimization; their count is subtracted from
the translational degrees of freedom.

[LAMMPS ellipsoid data](system-import.md) accepts both flag one bodies
and flag zero points. The fourth Atoms field is density for a body and
mass for a point, matching the source. Only flag one particles appear
in the Ellipsoids section; its count must match the finite-body count.
Point orientations default to identity and point velocity rows must have
zero spin. Other cell, image, velocity and mass override rules apply.

`GayBerne` treats zero-shape solvent types as ordinary LJ for point/point
pairs. In mixed contact geometry, source `gayberne` substitutes unit
semiaxes for a zero-shape point. This is a source convention, independent
of sigma and distinct from a zero-radius geometric limit. The point's
relative well depths must be isotropic; its rotation is ignored and its
torque is exactly zero. Finite equal-axis particles retain their physical
inertia and the existing spherical branch.

`RESquared` has three distinct branches: integrated body/body,
integrated body/point solvent, and ordinary LJ point/point. Equal positive
axes still select an integrated spherical body. For a mixed pair, enlarge
the body's axes by `sigma/2` only when computing contact distance. With
`G=R*diag((a+sigma/2)^2)*R.T`, `B=R*diag(well)*R.T+I`, direction `n`,
`h=r-(n.G^-1.n)^(-1/2)` and `chi=2*n.B^-1.n`,

```text
U_alpha = 3*sigma^3*p_alpha^3/(4*pi*h^3) * A/m_alpha
          * (sigma/h)^n_alpha * (1+o_alpha*chi*sigma/h)
          * product_axes [axis/(axis+h/p_alpha)]
attractive: m=-36, n=0, o=3, p=2
repulsive:  m=2025, n=6, o=45/56, p=60^(1/3)
```

The solvent's supplied well triplet is ignored; positive dummy values
such as `(1,1,1)` keep the explicit type table complete. Hamaker amplitude
has its source mixed-pair meaning. For point/point pairs it is ordinary
LJ epsilon. Every pair coefficient remains explicit. Forces, body torque
and all nine work components differentiate these expressions analytically.
Nonpositive surface separation is rejected. `cutoff_mode="energy_shift"`
shifts only point/point LJ energy; integrated branches remain unshifted.
Ordinary molecular weights, `PeriodicImages`, self images and translated
image exclusions retain their existing behavior.

Permanent body moments require a finite body. Isotropic induced point
response with zero permanent moments works in mixed storage and adds no
spin degree of freedom. Anisotropic response on a point is rejected.
[Complete synthetic run file](../examples/mixed-aspheres.json).

The [benchmark](../benchmarks/mixed_aspheres.py) compares 14 unchanged
source NVE trajectories, including reversed pair order, finite integrated
spheres, point LJ, cutoff shifts and primitive images. Source uses
disjoint ordinary NVE and NVE/asphere groups; its asphere fixes reject
points in their own group. Six native NVE/NVT/NPT refinements use the
complete mixed kinetic count and second-order conserved energies.
All 20 continuations are exact. The known source mixed Gay-Berne torque
omits a well-derivative factor at `mu=2`: source trajectory gates use
`mu=1`, while a separate check differentiates unchanged source energy
at `mu=2` and retains the discrepancy.
[Measurements and reproduction](../benchmarks/results/mixed-aspheres/README.md).

References consulted: local `doc/src/pair_resquared.rst`,
`pair_gayberne.rst`, `src/ASPHERE/pair_resquared.cpp`,
`pair_gayberne.cpp`, `fix_nve_asphere.cpp`, `fix_nh_asphere.cpp`,
`compute_temp_asphere.cpp`, `compute_erotate_asphere.cpp`, and
`src/atom_vec_ellipsoid.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Native global mixed NVT/NPT
counts and integrates every point/body degree; source ensemble fixes
require separate groups. No source torque defect is copied.
