# JKR adhesion with tensile contact memory

`JKRContact` (`jkr_contact`) and `JKRPlane` (`jkr_plane`) implement
Johnson-Kendall-Roberts adhesive contacts between elastic spheres or
against a fixed material plane. Unlike [DMT](material-contacts.md), a
formed JKR contact retains attraction after geometric separation, until
pull-off. Formation, retention and detachment run inside the native engine.

```python
from matterweave import JKRContact, JKRPlane

powder = JKRContact(young_modulus=1000., poisson_ratio=.25,
    surface_energy=.2, damping="viscoelastic", normal_damping=4.,
    tangential_damping=.5, friction=.4, rolling=(20.,.2,.04),
    twisting="marshall")
plane = JKRPlane(young_modulus=1000., poisson_ratio=.25,
    surface_energy=.2, axis="z", position=0., side="lower")
```

```json
{"style":"jkr_contact", "young_modulus":1000, "poisson_ratio":0.25,
 "surface_energy":0.2, "damping":"viscoelastic", "normal_damping":4,
 "tangential_damping":0.5, "friction":0.4,
 "rolling":[20,0.2,0.04], "twisting":"marshall"}
```

Material parameters and derived Hertz/Mindlin coefficients follow
[MaterialContact/MaterialPlane](material-contacts.md). Surface energy
must be positive (default .1); use the material Hertz model for zero
surface energy. Normal damping supports none/velocity/mass_velocity/
viscoelastic. Restitution-derived damping and `limit_damping` are rejected
for adhesion. Pair exclusions and optional plane selection/conveyor motion
follow the other modular contacts.

## Contact radius, force and pull-off

Let E be the effective modulus (Young modulus divided by
`2*(1-nu^2)`), gamma the surface energy, R the effective radius and delta
the geometric overlap. Contact radius a solves

```text
delta = a^2/R - 2*sqrt(pi*gamma*a/E)
F_elastic = (4*E/3)*a^3/R - 4*sqrt(pi*gamma*E)*a^(3/2)
```

The source uses a closed radical expression for a. Native uses a bounded,
monotone solve on the high-radius branch, scaled by the zero-overlap
contact length and the Hertz contact length. The bounded dimensionless
equation avoids the source expression's large dimensional intermediate
powers. Unresolvable parameter scales raise an error.

New contacts require strictly positive geometric overlap, matching the
source's squared-distance test. A previously formed contact persists while
its separation gap is strictly below

```text
gap_pull = (3*pi^2/16)^(1/3) * (R*gamma^2/E^2)^(1/3)
```

This is the source's maximum-tensile-force threshold, where elastic force
is `-3*pi*gamma*R`. It is not the more distant mathematical fold of the
fixed-separation radius branch. At pull-off the source-defined contact
ends and its memory is removed. A detached pair approaching from a gap
does not regain attraction until it overlaps again. Exactly at touch, a
retained contact is active and a fresh contact is inactive.

The normal damping prefactor uses the actual JKR contact radius for
viscoelastic damping. Sliding, rolling and twisting friction caps use
`abs(F_elastic+6*pi*gamma*R)`, before normal damping. Mindlin stiffness
and Marshall twist coefficients also use the actual contact radius.
Pair sliding torque arms remain `Ri-delta/2` and `Rj-delta/2`, including
negative overlap, as in the source. Rolling and twist torques are equal
and opposite. Fixed-plane forces and torques are external and have no
global pressure virial.

## Branch energy and contact state

On the active branch, the native stored energy is

```text
U(a) = 8*E*a^5/(15*R^2)
       - 8*sqrt(pi*gamma*E)*a^(7/2)/(3*R) + 2*pi*gamma*a^2
```

Its overlap derivative is the elastic normal force. It is a branch
diagnostic with the natural zero at a=0; creation at finite contact radius
and detachment jump between the inactive and active branches. These
hysteretic dynamics do not define one globally conservative Hamiltonian,
even without dashpots or sliding. The source reports zero granular contact
energy. Forces and pressure comparisons require no energy correction.

A contact is retained by the presence of its owning model's history row,
including when all seven spring values are zero. It uses the same
ten-entry modular record as [rotational contacts](granular-resistance.md),
with repeated particle ID for a plane. No extra implicit mutable state is
stored on the model. Force evaluation returns the updated history;
dynamics carries it automatically. A freshly imported separated system
has no pre-existing bridges. The scalar State API can initialize retained
history explicitly, or a checkpoint can preserve previously formed bridges.

Pair search includes the possible pull-off gap beyond the sum of radii.
It retains the engine's one-minimum-image convention and cutoff/cell-size
validation. Sphere ensembles and protocol continuation reuse existing
integration hooks. Checkpoints embed parameters, the active-contact rows,
all springs and actual forces/torques. Restart from a separated tensile
bridge remains exact through later pull-off. An ensemble/protocol boundary
does not erase contacts or advance springs twice. RATTLE and minimization
remain unsupported for these history/velocity contact models.

## Validation and references

The [reproducible benchmark](../benchmarks/results/jkr/README.md) compares
46 dynamic cases, 5,606 snapshots and 46 exact continuations against
unmodified LAMMPS. Sixteen additional loading/unloading/recontact cycles
contain 256 force/contact-state comparisons. Cases include unequal-radii
impacts, dense 64-sphere systems, four damping laws, both sliding laws,
rolling/Marshall twisting, all plane orientations and complete tensile
pull-off trajectories.

Independent tests check the implicit radius equation, scaling, analytic
pull-off force, equilibrium, active-branch energy gradients and virial,
history-dependent formation/retention/clearing, wall selection, and exact
restart/protocol continuation from a separated zero-spring tensile bridge.

The local manuals `doc/src/granular_normal_models.rst`,
`granular_damping_models.rst`, `granular_tangential_models.rst`,
`pair_granular.rst` and `fix_wall_gran.rst` were consulted with
`src/GRANULAR/gran_sub_mod_normal.cpp`, `granular_model.cpp`,
`pair_granular.cpp`, `fix_wall_gran.cpp` and the modular damping/sliding/
rolling/twisting implementations, at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
Plastic contacts, per-type material mixing, additional tangential histories
and synchronized Verlet remain separate work.
