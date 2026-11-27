# Sliding, rolling and twisting sphere contacts

`GranularSDS` (`granular_sds`) and `GranularSDSPlane`
(`granular_sds_plane`) provide modular spring-dashpot-slider contact laws.
They combine Hooke/Hertz normal loading, linear/Mindlin sliding, SDS rolling
and SDS or Marshall twisting. They use the native finite-sphere engine,
with scalar/array dynamics, all supported sphere ensembles, run files,
protocols and exact restart.

```python
from matterweave import GranularSDS, GranularSDSPlane

contacts = GranularSDS(normal_stiffness=1000., normal_damping=4.,
    method="hertz", damping="viscoelastic", tangential="mindlin",
    tangential_stiffness=300., tangential_damping=.5, friction=.4,
    rolling=(20.,.2,.04), twisting="marshall")
plane = GranularSDSPlane(axis="z", position=0., side="lower",
    normal_stiffness=1000., rolling=(20.,.2,.04), twisting=(10.,.2,.03))
```

```json
{"style":"granular_sds", "normal_stiffness":1000,
 "normal_damping":4, "method":"hertz", "damping":"viscoelastic",
 "tangential":"mindlin", "tangential_stiffness":300,
 "tangential_damping":0.5, "friction":0.4,
 "rolling":[20,0.2,0.04], "twisting":"marshall"}
```

These models require sphere radii. All stiffness/damping/friction values
are nonnegative; normal stiffness is positive. The classic
[GranularContact/GranularPlane](sphere-contacts.md) models retain their
original conventions. In the modular models sliding history is always
enabled; `history` is not an input switch. Optional `rolling` and
`twisting` default to `None`. Each numeric rotational triple is
`(stiffness,damping,friction)`. All values use the simulation's units.

## Normal and sliding laws

With overlap delta>0, effective radius R and normal from j to i, the elastic
normal force is Kn delta for Hooke and Kn sqrt(R delta) delta for Hertz.
Pairs use R=Ri Rj/(Ri+Rj) and reduced mass m=mi mj/(mi+mj); a plane uses
the sphere radius and mass. These two models have no cohesion or force
outside contact; [material models](material-contacts.md) add DMT adhesion.

Normal damping subtracts eta times the separating normal speed. `damping`
selects eta=0 (`none`), gamma (`velocity`), gamma m (`mass_velocity`,
default), or gamma m sqrt(R delta) (`viscoelastic`), where gamma is
`normal_damping`. `limit_damping=True` prevents an attractive total normal
force. Sliding damping is **a ratio**, `tangential_damping * eta`, unlike
the separate classic tangential coefficient.

`tsuji` and `coeff_restitution` additionally derive eta from a requested
restitution supplied as `normal_damping`.
[Equations, endpoint limits and source conventions](material-contacts.md)
describe these options.

`tangential="linear_history"` uses sliding stiffness Kt;
`"mindlin"` uses Kt sqrt(R delta). If omitted, Kt=2 Kn/7. Sliding
velocity includes center translation and the radius-weighted spins.
The remembered displacement is projected into the current contact plane
and rescaled to preserve length before adding the half-step slip velocity
times dt. Projection follows the reference threshold
`abs(history dot normal)*stiffness > 1e-10*friction_limit`.
The trial force is minus spring force minus damping, capped at
`friction * abs(total_normal_force)`; the spring is reset to the capped
force's elastic component. The reference suppresses an over-limit initial
damping force if spring displacement is exactly zero; native positive
stiffness models preserve that behavior.

Pair sliding torques use arms `Ri-delta/2` and `Rj-delta/2`, whose sum is
the center separation. Slip still uses the original radii, matching
`pair granular`. This differs from the classic radius-arm convention and
from proportional overlap arms. `lever_arm` must retain its default
`"radius"`; it does not override modular geometry. Total pair angular
momentum, including orbital momentum, is conserved. As in the reference,
the half-step velocity scheme and radius-based slip can produce artifacts
for large size ratios; synchronized Verlet is separate work.

## Rolling and twisting

For relative angular velocity w=wi-wj and normal n, rolling velocity is
`R*(w cross n)`. Its vector displacement is rotated/rescaled and advanced
like sliding displacement. The pseudo-force is minus rolling stiffness
times displacement minus rolling damping times rolling velocity. Its cap
is `rolling_friction * abs(total_normal_force)`. The pseudo-force adds no
center force or pressure virial. It gives torque
`R*(n cross pseudo_force)` on i and the opposite torque on j.

Twisting accumulates scalar angle with speed `w dot n`. The trial torque
is `-Ktw*angle-Gtw*speed`. The SDS triple supplies Ktw, Gtw and mutw
directly. `twisting="marshall"` instead uses contact radius
a=sqrt(R delta) and derives
`Ktw=Kt*a^2/2`, `Gtw=sliding_damping*a^2/2`,
`mutw=2*friction*a/3`. Kt here is the input sliding coefficient, before
Mindlin's contact-radius factor, matching the implementation.
The twist torque is capped at mutw times the normal-force magnitude.
The source's clipping rule follows the sign of the current twist speed,
including setting torque and angle to zero if the speed is zero while
the trial torque exceeds the cap. The spring is reset accordingly.
The normal torque is equal and opposite on the two spheres.

Zero-stiffness models use a capped pure dashpot and retain no elastic
displacement for that spring. This gives a finite, defined limit where
the reference history rescaling can divide by zero. Stored elastic energy
is the normal contact energy plus each instantaneous spring energy; it is
a diagnostic under friction, damping, Mindlin loading/unloading and
frame/history changes. The reference reports zero contact potential energy.

## Planes, memory and continuation

Plane geometry, selection and tangential `wall_velocity` follow
[GranularPlane](walls-fields.md). Each model describes one fixed,
one-sided Cartesian plane, with nonperiodic normal. Rolling and twisting
use the sphere's angular velocity relative to a nonrotating plane. The
wall torque arm is the sphere radius. Wall force/torque is external and
the wall virial is excluded from the system pressure.

Memory rows are
`(model_index, first_ID, second_ID, sx,sy,sz, rx,ry,rz, twist)`.
Pair IDs are ordered, and plane records repeat the particle ID. On pair
reversal sliding displacement changes sign, whereas rolling displacement
and the twist scalar retain their sign. Old six-entry sliding records
coexist with these ten-entry records under separate model indices.
The owning model's required spring count is checked before dynamics or
restart. Leaving contact removes its history.

Keep the original contact-model order and parameters when carrying memory.
Checkpoints embed model definitions and every spring, plus the actual
integration force/torque and ensemble state. Existing sphere checkpoint
containers (18,24,25) are reused with model-defined spring row lengths;
old sliding-only archives remain readable. No extra update occurs at
restart or a protocol boundary. Minimization and RATTLE are rejected.

## Validation and sources

The [reproducible comparison](../benchmarks/results/granular-resistance/README.md)
covers 88 matched source cases and 10,808 snapshots with 88 exact
continuations. Independent held-center spin oscillators check the rolling
and twist equations, second-order convergence and spin angular momentum.
Tests cover friction caps, zero stiffness, Marshall coefficients, Cartesian
rotation, pair order, total angular momentum, clearing/ownership of memory,
mixed old/new histories, eight ensemble configurations and input-free
protocol continuation.

The local manuals `doc/src/pair_granular.rst`,
`granular_normal_models.rst`, `granular_damping_models.rst`,
`granular_tangential_models.rst`, `granular_rolling_models.rst`,
`granular_twisting_models.rst` and `fix_wall_gran.rst` were consulted with
`src/GRANULAR/granular_model.cpp`, `gran_sub_mod.cpp`,
`gran_sub_mod_normal.cpp`, `gran_sub_mod_damping.cpp`,
`gran_sub_mod_tangential.cpp`, `gran_sub_mod_rolling.cpp`,
`gran_sub_mod_twisting.cpp` and `fix_wall_gran.cpp`, at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The implemented source signs are authoritative where manual pseudo-force
signs differ. [Material Hertz/DMT and restitution-derived damping](material-contacts.md)
are available. Additional cohesive laws, per-type material mixing,
additional tangential histories and synchronized Verlet remain separate work.
