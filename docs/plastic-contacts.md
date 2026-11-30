# Elastic-plastic-adhesive contacts

`LinearPlasticContact` / `linear_plastic` and `NonlinearPlasticContact` /
`nonlinear_plastic` implement the source EPA linear and nonlinear normal
laws for spheres. `LinearPlasticPlane` / `linear_plastic_plane` and
`NonlinearPlasticPlane` / `nonlinear_plastic_plane` provide their fixed
Cartesian walls. These laws retain maximum overlap during each contact,
giving different loading and unloading forces and permanent work loss.

```json
{"style":"linear_plastic", "normal_stiffness":1000,
 "unloading_stiffness":5000, "plastic_range":0.1,
 "adhesive_stiffness":200, "cohesion_force":0.02,
 "normal_damping":4, "damping":"mass_velocity",
 "tangential":"linear_history", "tangential_stiffness":300,
 "friction":0.4, "rolling":[20,0.2,0.04], "twisting":"marshall"}
```

The [example](../examples/plastic-impact.json) runs a plastic sphere
impact through NVE and NVT stages. Supply sphere `radii`, masses, and
optional `angular_velocities`. Plane models additionally accept the
existing `axis`, `position`, `side`, `particles` and tangential
`wall_velocity` options. Wall forces do not contribute pair cell work.
Periodic lattice translations must remain tangent to a fixed wall.

## Normal laws

Let delta be overlap, dmax the largest overlap reached during the current
contact and R the effective radius: `Ri*Rj/(Ri+Rj)` for a pair and the
sphere radius for a plane. All lengths and coefficients use the native
units supplied by the user. Forces act only for positive geometric
overlap; separation removes both plastic and spring memory.

The linear law uses loading stiffness k1=`normal_stiffness`, maximum
unloading stiffness khat=`unloading_stiffness`, adhesive stiffness
kc=`adhesive_stiffness`, range phi=`plastic_range` and constant cohesion
f0=`cohesion_force`:

```text
dstar = khat/(khat-k1) * phi * 2*R
k2 = k1 + (khat-k1)*min(1,dmax/dstar)
d0 = (1-k1/k2)*dmax
F = min(k1*delta, max(k2*(delta-d0), -kc*delta)) - f0
```

Native requires khat>=k1>0. At khat=k1 it uses the elastic limit. At
phi=0 and khat>k1, k2=khat immediately. Both limits are defined directly,
avoiding undefined combinations of source divisions. The default range
is 0.5 and khat is 50000 for default k1=10000. Normal damping is subtracted
after selecting the elastic/plastic/adhesive branch.

The nonlinear law instead uses positive `young_modulus`,
`poisson_ratio` strictly between -1 and 0.5, `plastic_fraction` lambda in
[0,1), and `loading_exponent` m and `adhesive_exponent` n, both at least
one. Defaults are E=10000, nu=0.3, lambda=0.5, m=1.5, n=1 and kc=1000.

```text
Eeff = E/[2*(1-nu^2)]
k1 = (4/3)*Eeff*R^(2-m)
k2 = k1/(1-lambda)
dp = lambda^(1/m)*dmax
F = min(k1*delta^m, max(k2*(delta^m-dp^m), -kc*R^(2-n)*delta^n)) - f0
```

The plane retains the same identical-material compliance as the source
wall helper. Per-type material mixing is not inferred. For m=1.5 and
lambda=0, the normal force has the elastic Hertz material limit. Source
nonlinear EPA uses contact radius `sqrt(2*dp*R)` for Mindlin sliding,
viscoelastic damping and Marshall twisting. Native retains that factor
of two; the manual's stated radius lacks it. At lambda=0 this contact
radius is zero, even though the elastic normal force remains finite.
The linear EPA radius is `sqrt(delta*R)`.

## Springs, damping and energy

Both laws share [modular sliding/rolling/twisting](granular-resistance.md).
Supported normal damping is `none`, `velocity`, `mass_velocity` or
`viscoelastic`. Restitution-derived damping and `limit_damping` are
rejected because those source choices are incompatible with cohesive
EPA laws, including parameter choices with zero cohesion.

Friction loading excludes the dashpot and f0; on the adhesive branch it
also adds back the delta-dependent adhesive force. The source can return
a negative critical load on tensile unloading, which its slider can
turn into friction in the direction of slip. Native uses the magnitude
of that critical load so the limit is nonnegative. The benchmark compares
frictional compression and complete frictionless normal impacts, and
unit tests separately check friction direction during tensile unloading.

Reported normal energy integrates the active force from zero overlap at
fixed dmax, continuously across its adhesive/unloading/loading branches.
The constant cohesive term contributes `-f0*delta`. Spring energies are
added as in the modular models. This is a recoverable branch-energy
diagnostic; changing dmax produces irreversible work loss, so mechanical
energy is not conserved during plastic loading. Dissipated work is not
stored as heat or added to a conserved extended energy. LAMMPS reports
zero pair energy for these contact models. Energy minimization is rejected
for history- and velocity-dependent contact laws.

Maximum overlap is appended to the seven existing modular spring values.
It is unchanged by zero-time measurement or force refresh and advances
with a force step. An initial overlap supplies the current force but is
not permanently recorded until that first step, matching source history
updates. An unloading initial material state therefore needs an explicit
saved history or a checkpoint. Pair reversal changes the sliding vector
sign while rolling, twist and maximum overlap retain their orientation
rules. Different contact models retain separate histories.

All eight values, model coefficients, forces and thermodynamic state
survive native specifications and checkpoints. NVE, NVT, all supported
sphere NPT modes and fixed-cell Langevin share the existing sphere
integrators. Protocol continuation preserves history across stages and
does not require the original JSON file. Nonlocal radius/volume evolution
is available through [MDR contacts](mdr.md). General aspherical plastic
contacts and heat conversion remain outside these EPA laws.

## Validation

The [archived benchmark](../benchmarks/results/plastic-contacts/README.md)
contains 30 source controls and 4270 matched frames, covering two laws,
both tangential choices, four damping modes, sliding, rolling, twisting,
complete adhesive impacts and all six plane orientations. Here positions
match exactly, and maximum force/torque differences are below
`2.67e-15` / `2.78e-16`. Every control has an exact continuation; eight
additional NVE/NVT/NPT/Langevin continuations preserve all contact values.

Two imposed loading/unloading cycles add 1602 source frames and agree
in force within `5.33e-15`. Their work is checked independently from
analytic branch integrals. Linear plastic loss is reproduced within
`5.56e-16`; nonlinear trapezoidal integration differs by `7.23e-7`.

For constant linear k2, frictionless impact restitution is
`sqrt(k1/k2)`. For nonlinear EPA without adhesion it is
`sqrt([1-(m+1)*lambda+m*lambda^(1+1/m)]/(1-lambda))`.
Independent impact refinements reach errors `2.38e-7` and `9.76e-9`,
respectively. Unit tests cover frozen-memory energy gradients, cell work,
adhesive branches, separation/recontact, reversed storage order, mixed
memory sizes, elastic limits, validation and deleted-file protocols.

References: LAMMPS [granular pair manual](https://docs.lammps.org/pair_granular.html),
[normal models](https://docs.lammps.org/granular_normal_models.html) and
[granular walls](https://docs.lammps.org/fix_wall_gran.html); source
`src/GRANULAR/gran_sub_mod_normal.cpp`, `gran_sub_mod.cpp`,
`granular_model.cpp`, `gran_sub_mod_damping.cpp`,
`gran_sub_mod_tangential.cpp`, `gran_sub_mod_rolling.cpp`,
`gran_sub_mod_twisting.cpp` and `fix_wall_gran.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
