# Native rotating spheres and granular contacts

States can carry positive `radii` and three-component `angular_velocities`.
Solid sphere inertia is `I=2*m*R^2/5`. Velocity Verlet advances translation
and rotation with half force/torque kicks. A perfect sphere needs no
orientation quaternion. These calculations run natively in MatterWeave;
LAMMPS is only a validation reference.

```json
{
  "version": 1, "box": [8,8,8],
  "positions": [[2,2,2],[3.01,2,2]],
  "velocities": [[0.5,0.3,0.1],[-0.25,-0.1,0]],
  "masses": [1,2], "radii": [0.5,0.5],
  "angular_velocities": [[0.1,0.2,0.3],[-0.2,0.1,-0.3]],
  "potentials": [{
    "style": "granular", "method": "hooke", "history": true,
    "normal_stiffness": 1000, "tangential_stiffness": 300,
    "normal_damping": 4, "tangential_damping": 2, "friction": 0.4
  }],
  "dt": 0.0005, "steps": 400
}
```

Python uses `State(..., radii=..., angular_velocities=...)` and
`GranularContact(...)`. Omitted angular velocities default to zero. The
NumPy API accepts the same arrays in `periodic_md`. Its sphere path uses
the shared scalar force/integration engine and returns read-only arrays;
`workers` does not distribute this contact kernel. Other registered native
pair/bonded forces can be composed with sphere contacts.

## Contact law

For `delta=Ri+Rj-r>0`, `n=(xi-xj)/r`, reduced mass
`m_eff=mi*mj/(mi+mj)`, and normal relative speed `vn`:

```text
Fn = factor * (Kn*delta - m_eff*gamma_n*vn)
factor = 1                         (hooke)
factor = sqrt(delta*Ri*Rj/(Ri+Rj)) (hertz)
Ft_trial = -factor*(Kt*shear + m_eff*gamma_t*slip)
|Ft| <= friction * |Fn|
```

Surface slip includes particle translation and rotation. The force on
the other sphere is opposite. Torque is `-arm_i*(n cross Ft)` on each
sphere with its own arm. `limit_damping=true` clips negative normal force
to zero. Outside contact the force and history vanish. Coincident centers
are an error because a contact normal is undefined.

Without `history`, there is only tangential viscous friction and its
Coulomb cap. With `history=true`, shear advances once per timestep,
projects onto the contact plane and adjusts on sliding. Tangential
stiffness defaults to `2*Kn/7`; damping defaults to zero. A supplied
`tangential_stiffness=0` safely disables the spring. Repeated force queries
do not advance memory. History uses canonical particle IDs, so storage
reordering preserves it. Multiple history models have separate ordered
model indices. Preserve their order when carrying state between calls.

`lever_arm="radius"` matches classic LAMMPS `gran/hooke`,
`gran/hooke/history` and `gran/hertz/history`. At finite overlap, arms
sum to `Ri+Rj`, while centers are separated by `r`; their orbital and spin
torques therefore do not cancel exactly. `lever_arm="overlap"` scales
both arms by `r/(Ri+Rj)` in slip and torque, giving exact pair angular
momentum balance. This is a deliberate optional difference from the
classic model. The native history law retains the classic zero-shear
dashpot behavior: if its trial force exceeds the cap with zero shear,
the history model sets tangential force to zero. The zero-stiffness case
instead caps the dashpot directly, avoiding division by zero.

Per-interaction or top-level `special_bonds.lj` weights scale forces,
torques and stored elastic energies. A zero weight excludes a contact.
Open, orthorhombic, restricted triclinic and partly periodic cells are
supported. The largest pair contact distance cannot exceed half the
shortest periodic face height.

## Energy, temperature and output

`kinetic_energy` includes translational and rotational kinetic energy.
Both are available separately as `translational_kinetic_energy` and
`rotational_kinetic_energy`. `kinetic_temperature` retains its translational
`3*N` convention, excluding spin. The CLI adds a `rotational_kinetic`
column for sphere runs. Dumps include `radius omegax omegay omegaz`.
Evaluations/array Frames carry torques as well as forces.

Native elastic diagnostics are `Kn*delta^2/2` for Hooke and
`2*Kn*sqrt(R_eff)*delta^(5/2)/5` for Hertz. History adds the instantaneous
spring energy `factor*Kt*|shear|^2/2`. These are stored elastic energies,
not a conserved Hamiltonian for frictional or history-dependent dynamics.
Damping, sliding and the classic Hertz tangential law are dissipative or
nonconservative. Classic LAMMPS granular pair styles report zero pair
potential energy; the benchmark compares forces, torques, spin, kinetic
energies and virials, rather than matching that zero-energy convention.

Velocity-dependent forces are evaluated at the integration half-step
velocities. Frames report these integration forces, not a second force
evaluation at completed velocities. Pressure combines that virial with
completed translational velocities; spin does not enter its kinetic term.

## Full-body thermostats

The array engine supports `nvt=NoseHoover(temperature=.1, tdamp=.2)` for
spheres, including chains, substeps and temperature ramps. Both center
velocities and angular velocities are scaled. Temperature and thermostat
masses use all `6*N` translational/rotational degrees of freedom; no bulk
motion is removed automatically. The CLI `--body-temperature` reports the
same full-body temperature, while `--temperature` retains its translational
convention. Conservative constant-target systems report extended energy.
Ramps and velocity-dependent/history contacts return `None` for this
diagnostic, because friction and contact history exchange or dissipate
mechanical energy independently of the thermostat.

The scalar and array engines also accept
`thermostat=Langevin(temperature=.1, damp=.2, seed=91, omega=True)`.
Omitting `omega` thermostats translation only. With `omega=True`, the
rotational drag torque is `-(10/3)*I*omega/damp`, and each component's
uniform random torque has variance `2*(10/3)*I*T/(damp*dt)`. This matches
LAMMPS `fix langevin ... omega yes`, including the spherical
rotational/translational diffusivity ratio. A separate random stream
preserves existing translational and ellipsoid trajectories. Temperature
ramps and particle selection act on both translation and spin. `zero=True`
removes mean random translational force only. The ellipsoid `angmom`
option and sphere `omega` option require their respective representations.

Both bath types compose with native pair potentials, Hooke/Hertz contacts,
friction and contact memory. NVT and Langevin have exclusive thermostat
control. The [staged sphere example](../examples/thermostatted-spheres.json)
demonstrates switching from NVT to a Langevin bath while retaining contact
history:

```sh
matterweave --input examples/thermostatted-spheres.json --body-temperature \
  --pressure --steps 150 --checkpoint spheres.npz --dump spheres.dump > spheres.csv
matterweave --resume spheres.npz --steps 150 --body-temperature \
  --pressure > continued.csv
```

## System import and restart

LAMMPS `Atoms # sphere` data rows use
`id type diameter density x y z [ix iy iz]`. Native import computes each
mass from density times sphere volume, retains sparse IDs and image flags,
and reads `Velocities` rows as `id vx vy vz omegax omegay omegaz`.
Explicit `mass_by_type` overrides are allowed. A Masses section is rejected
for sphere data because its mass is specified per particle.

Checkpoint version 17 stores radius, spin, torque, integration force,
integration virial and elastic energy; version 18 also stores contact
memory. Saving the actual integration force/torque is essential for exact
restart with damping. Resuming does not recompute them at completed
velocities or advance shear a second time. Protocol stages retain them
across NVE boundaries. Older point-particle checkpoint formats remain
readable. Failed validation preserves the previous checkpoint.

Thermostatted spheres use checkpoint version 24, retaining radius, spin,
actual integration forces/torques, pressure virial, energy, contact memory
and either the NVT chain state or Langevin configuration. Continuation
is exact, including during ramps. Protocol transitions refresh forces when
entering or leaving a Langevin bath without advancing shear history twice.
Versions 17 and 18 remain the formats for unthermostatted sphere runs.

Sphere dynamics supports fixed-cell NVE, NVT and Langevin, including
dissipative contact laws. Spherical barostats, RATTLE, general aspherical
particles, rolling/twisting resistance and cohesive contacts are separate
extensions. Velocity-dependent contact models reject energy minimization.

## Validation and references

[Reproducible benchmark](../benchmarks/sphere_contacts.py) and
[measured results](../benchmarks/results/sphere-contacts/README.md) cover
oblique impacts and dense polydisperse 64-sphere systems with changing
contacts and periodic neighbor rebuilding. Tests separately check solid
sphere inertia, free spin, constant torque, elastic force gradients,
six virials, restitution, friction limits, contact memory, ID reordering,
CLI/import/dumps, protocol continuation and exact restart.

Both [the contact manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_gran.rst)
and [sphere integrator manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nve_sphere.rst)
were consulted with `src/GRANULAR/pair_gran_hooke.cpp`,
`pair_gran_hooke_history.cpp`, `pair_gran_hertz_history.cpp` and
`src/fix_nve_sphere.cpp`, at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`.

Thermostat conventions were checked against the
[NVT/sphere manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nvt_sphere.rst)
and `src/fix_nh_sphere.cpp`, `src/fix_nh.cpp`, `src/compute_temp_sphere.cpp`,
plus the [Langevin manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_langevin.rst)
and `src/fix_langevin.cpp` (`omega_thermostat`).
[Matched thermostat controls, analytic checks and equilibrium measurements](../benchmarks/results/sphere-thermostats/README.md)
cover these additions separately from the original NVE contact benchmark.
