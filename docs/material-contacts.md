# Material Hertz, DMT adhesion and restitution damping

`MaterialContact` (`material_contact`) and `MaterialPlane`
(`material_plane`) derive Hertz contact coefficients from an isotropic
material's Young modulus and Poisson ratio. Positive `surface_energy`
adds Derjaguin-Muller-Toporov (DMT) adhesion. Both compose with the
[modular sliding, rolling and twisting laws](granular-resistance.md).

```python
from matterweave import MaterialContact, MaterialPlane

powder = MaterialContact(young_modulus=1000., poisson_ratio=.25,
    surface_energy=.2, damping="viscoelastic", normal_damping=4.,
    tangential_damping=.5, friction=.4, rolling=(20.,.2,.04),
    twisting="marshall")
plane = MaterialPlane(young_modulus=1000., poisson_ratio=.25,
    surface_energy=.2, axis="z", position=0., side="lower")
```

```json
{"style":"material_contact", "young_modulus":1000,
 "poisson_ratio":0.25, "surface_energy":0.2,
 "damping":"viscoelastic", "normal_damping":4,
 "tangential_damping":0.5, "friction":0.4,
 "rolling":[20,0.2,0.04], "twisting":"marshall"}
```

The default Young modulus is 1e4, Poisson ratio .3 and surface energy zero.
Young modulus must be positive, Poisson ratio strictly between -1 and .5,
and surface energy nonnegative. The model describes one identical elastic
material for all its pairs; it does not automatically mix per-type materials.
All quantities use the simulation's units. Sphere radii are required.

## Material compliance and contact energy

With Young modulus E and Poisson ratio nu, the effective elastic modulus
is `Eeff=E/[2*(1-nu^2)]`, giving normal Hertz coefficient `Kn=4*Eeff/3`.
If tangential stiffness is omitted, it is `Kt=8*Geff`, with
`Geff=E/[4*(2-nu)*(1+nu)]`. The default sliding law is Mindlin; an
explicit nonnegative `tangential_stiffness` overrides this derived value.
`normal_stiffness` and `method` are derived, rather than input parameters.

These compliances follow the source's **identical-material convention
for both pairs and planes**. A plane is fixed kinematically and has
infinite inertial mass, but its elastic compliance includes both same-material
surfaces; it is not an elastically rigid half-space. For an intended rigid
half-space against the specified sphere material, doubling the supplied
plane Young modulus gives the corresponding normal/shear compliance.

Let overlap be delta, effective radius R and `Fc=4*pi*surface_energy*R`.
The elastic DMT normal force and native contact energy are

```text
F_elastic = Kn*sqrt(R*delta)*delta - Fc
U = (2/5)*Kn*sqrt(R)*delta^(5/2) - Fc*delta
```

Force acts only for delta>0; the potential is continuous and zero at
touch, while adhesive force has a jump there. There is no tensile bridge
outside geometric overlap. Zero surface energy recovers ordinary Hertz.
DMT's zero-load overlap is `(Fc/(Kn*sqrt(R)))^(2/3)`, with well energy
`-3*Fc*delta/5`. These formulas are checked independently of the source.

Normal damping is added using the chosen modular law. Adhesive friction
limits use `abs(F_elastic+2*Fc)`, before normal damping. This is
`Kn*sqrt(R*delta)*delta+Fc`, and remains positive even where total normal
force is zero. The same loading controls sliding, rolling and twisting
caps. DMT rejects `limit_damping` and restitution-derived damping, matching
the source's restrictions. Zero surface energy supports both options.

## Restitution-derived normal damping

All modular sphere/plane models also accept `damping="tsuji"` or
`"coeff_restitution"` without adhesion. For these choices,
`normal_damping` is a requested restitution e in [0,1], rather than a
dashpot coefficient. The resulting damping prefactor is
`eta=alpha*sqrt(m_eff*Knd)`, where Knd=Kn for Hooke and Kn times the
contact radius for Hertz. Sliding damping remains its specified ratio
times eta.

For `coeff_restitution`, Hooke uses
`alpha=-2*log(e)/sqrt(pi^2+log(e)^2)`; Hertz uses the same expression with
sqrt(5) replacing 2. At e=0 native uses the finite limiting value (2 or
sqrt(5)); the reference's log(0) calculation is undefined. At e=1 this
law gives zero damping. Contact timesteps still control measured collision
accuracy. Clipping attractive damping with `limit_damping` changes the
resulting restitution.

Tsuji uses the source's degree-six fit, including the sqrt(2) correction
added in September 2026:

```text
alpha = sqrt(2)*(1.2728 - 4.2783*e + 11.087*e^2 - 22.348*e^3
                + 27.467*e^4 - 18.022*e^5 + 4.8218*e^6)
```

It approximates Hertz restitution and does not exactly reproduce each
requested value, especially for Hooke. The polynomial also leaves small
residual damping at e=1. The implementation retains these source
conventions; the benchmark records actual collision restitution and
compares Hooke with its exact damped-oscillator solution.

## Dynamics, restart and validation

All supported sphere ensembles and protocols, plane selection/conveyors,
contact memory, torques, virials and self-contained restart use the existing
modular engine. Top-level or per-model `special_bonds` can exclude or scale
pair contacts. The material parameters and every spring are embedded in
checkpoints; continuation through future adhesive contact formation is exact.
The stored elastic energy is a diagnostic under dissipative laws; the
source reports zero granular contact energy. RATTLE/minimization remain
unsupported for these velocity/history contact models.

The [reproducible comparison](../benchmarks/results/material-contacts/README.md)
covers 68 cases and 54,628 source snapshots, with 68 exact continuations,
including dense 64-sphere systems, all plane orientations and complete
restitution collisions. Forty-eight analytic adhesive equilibria span
moduli, Poisson ratios, surface energies and unequal radii. Tests check
force-energy gradients, virials, adhesion-adjusted friction, endpoint
damping limits, material compliance, run-file exclusions and exact ensemble
continuation before future contacts.

The local manuals `doc/src/granular_normal_models.rst`,
`granular_damping_models.rst`, `granular_tangential_models.rst`,
`pair_granular.rst` and `fix_wall_gran.rst` were consulted with
`src/GRANULAR/gran_sub_mod.cpp`, `gran_sub_mod_normal.cpp`,
`gran_sub_mod_damping.cpp`, `gran_sub_mod_tangential.cpp`,
`granular_model.cpp` and `fix_wall_gran.cpp`, at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
[JKR tensile bridges](jkr-contacts.md) are available through `JKRContact`
and `JKRPlane`. Plastic contacts, per-type material mixing, additional
tangential histories and synchronized Verlet remain separate work.
