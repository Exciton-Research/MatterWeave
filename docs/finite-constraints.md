# Center-distance constraints with rotating particles

`Rattle` constrains center distances for spheres, ellipsoids and mixed
point/body systems. Positions and translational velocities are projected
onto the same fixed-distance surface as ordinary point particles.
Body torques, free rotation, spin angular momentum and rotational
thermostats continue independently. These are center constraints;
off-center body anchors and rigid assembly orientation constraints are
separate models.

```python
from matterweave import NoseHoover, Rattle
from matterweave.array_md import periodic_md

frames = periodic_md(positions, velocities, box, masses=masses,
    semiaxes=semiaxes, quaternions=quaternions,
    angular_momenta=angular_momenta, potentials=potentials,
    constraints=Rattle(((0,1,2.),)), nvt=NoseHoover(.1,.3),
    dt=.0001, steps=20, pressure=True)
```

Serial NVE/Langevin and array fixed-cell NVE/Nose-Hoover NVT/Langevin
use the ordinary interfaces. Constraints can link bodies to points,
other bodies, or points to points. Initial positions and velocities are
made feasible. Independent distances retain the existing tolerance and
iteration controls. NPT, custom integration and hard reflections with
constraints remain unsupported. The [complete input](../examples/finite-constraints.json)
uses a synthetic mixed-body NVT model.

Each independent center distance removes one translational degree of
freedom. For `Nc` distances, the complete kinetic count is
`3*N+3*N_body-Nc`; positive-radius spheres have `N_body=N`.
NVT chain masses and `kinetic_temperature(...,include_rotation=True)`
use that count. Spin energy is excluded from center pressure. A point
contributes no spin, even in mixed storage. Uniform thermostat scaling
preserves tangent velocities. Langevin center forces are projected by
RATTLE; separate spin baths retain the usual sphere/ellipsoid conventions.

Frame `forces` contains the ordinary physical/bath integration forces;
`constraint_forces` exposes the continuous completed-state reactions.
They solve `J M^-1 J.T lambda = -|v_i-v_j|^2-J M^-1 F` for the distance
graph. Constraint forces act through centers, so their torque about the
pair center vanishes. Pressure adds their continuous holonomic work,
including lower shear components when the physical force is noncentral.
Conservative/bath force and work caches are retained separately from these
diagnostics. Restart reconstructs the reactions at the completed state
without adding constraint work twice. Contact histories likewise advance
once per physical timestep; a frictional constrained-sphere regression
checks exact continuation.

`minimize(...,constraints=...)` also supports finite bodies. It projects
center search directions and coordinates, while retaining the scaled
orientation torque directions. A step can rotate a body when the centers
have already converged. The projected force norm includes both tangent
translation and independent orientation gradients. Particle masses do not
change the optimization metric. Velocities, spin and MD step are preserved.
Source SHAKE/RATTLE minimization replaces distances by stiff harmonic
restraints; this native minimizer keeps exact distances.

Protocols, run files and checkpoints embed the constraint topology and
reduced kinetic count. Existing finite-body and point archives remain
readable. The [benchmark](../benchmarks/finite_constraints.py) compares 18
source controls, 558 frames, unconstrained spin with constrained centers,
mixed GB/RE2 forces, and full-body constrained NVT. Six native energy
refinements use recorded larger pair amplitudes to keep integration drift
above arithmetic roundoff. All 24 continuations are exact. An independent
charged-dimer plus body-dipole minimum has energy `-2.2` with distance two.
[Measurements and reproduction](../benchmarks/results/finite-constraints/README.md).

References consulted: local `doc/src/fix_shake.rst`,
`src/RIGID/fix_rattle.cpp`, `fix_shake.cpp`,
`src/ASPHERE/fix_nve_asphere.cpp`, `fix_nh_asphere.cpp`,
`src/atom_vec_hybrid.cpp`, `atom_vec_ellipsoid.cpp` and
`src/MOLECULE/atom_vec_bond.cpp` at revision
`06428256f980b63d014d81b9ad973a6141976a1b`. Source controls use hybrid
ellipsoid/bond storage. Mixed source NVE uses disjoint point/asphere
groups. Source reports finite-step constraint impulses; native reports
continuous reactions. Raw force/pressure differences, including amplified
roundoff from small-timestep impulse estimation, are retained.
