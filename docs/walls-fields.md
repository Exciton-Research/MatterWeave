# Planar confinement and external loading

`GranularPlane` (`granular_plane`) confines rotating spheres with a
one-sided Cartesian wall. `UniformField` (`uniform_field`) applies gravity,
constant forces, or both to point particles or spheres. Both participate
in native run files, protocols and self-contained checkpoints.

```json
"potentials": [
  {"style":"granular_plane", "axis":"z", "position":0, "side":"lower",
   "normal_stiffness":1000, "normal_damping":20,
   "tangential_stiffness":300, "tangential_damping":10,
   "friction":0.4, "history":true},
  {"style":"uniform_field", "acceleration":[0,0,-1]}
]
```

Supply sphere `radii` and a nonperiodic wall-normal direction, e.g.
`"periodic":[true,true,false]`. A lower wall keeps particles above its
position; an upper wall keeps them below it. Use a separate model per
plane. `particles` optionally selects particle IDs (zero-based rows in
run files), allowing separate wall materials or field groups.

## Wall contacts

The wall is the infinite-mass/radius limit of the
[sphere contact law](sphere-contacts.md): reduced mass is particle mass,
effective Hertz radius is particle radius, and overlap is
`R - signed_distance_to_plane`. Hooke/Hertz, damping, Coulomb friction,
tangential stiffness/history and damping limits use the same parameters.

`wall_velocity` supplies tangential conveyor motion. Its normal component
must be zero because plane position is fixed. Periodic lattice translations
must be tangent to the wall; tilted cells are checked too. The one-sided
potential keeps repelling a center that crosses the plane, rather than
reversing the normal. Resolve contact with a sufficiently small timestep
instead of relying on this deep-penetration continuation.

`lever_arm="radius"` uses the classic radius in slip and torque.
`"overlap"` uses nonnegative center-to-plane distance. Wall memory records
are `(model_index, particle_ID, particle_ID, sx, sy, sz)`. Each wall and
pair-contact model has separate records; retain model order when carrying
memory. Leaving contact clears wall memory. A pair/wall record mismatch
is rejected, including before an initial restart frame is emitted.

Wall reactions are external. Their virial is excluded from global pressure,
matching LAMMPS `fix wall/gran`; forces, torques and stored elastic energy
are still reported. Internal mechanical pressure differs from loading on
a boundary.

## Uniform fields

For selected particles, `F_i = mass_i*acceleration + force`, with energy
`-F_i dot unwrapped_position_i`. A constant force gives different
accelerations to unequal masses. Components are supplied directly, without
normalization or unit conversion. No field torque is added.

Default `virial_mode="none"` excludes the body-force virial, as with
LAMMPS gravity. `"position"` includes `x_a*F_b` about the fixed origin;
this depends on origin for a nonzero net force. Use it when a diagonal
barostat must include the field's affine energy derivative. The default
excluded virial does not imply extended-energy conservation under changing
volume. Fixed-cell conservative dynamics and minimization include field
potential energy normally.

Native field energy is always included. LAMMPS gravity requires
`fix_modify energy yes` to include it in thermodynamic potential energy.
Native minimization also includes the field forces; the LAMMPS gravity
fix itself is not invoked during minimization.

## Validation and limits

[Benchmark](../benchmarks/wall_loading.py) and
[results](../benchmarks/results/wall-loading/README.md) compare gravity-loaded
rolling, conveyor shear and a Hertz bounce against LAMMPS, including full
trajectories, spin, torque, kinetic energy, six pressure components and
exact midpoint restart. Independent checks cover constant acceleration,
wall energy gradients, `Kn*delta=mg`, and the zero-initial-spin solid-sphere
rolling limit `v_final=5*v_initial/7` with radius lever arms.

The reference uses modular `wall/gran granular` with mass-velocity damping
for Hooke and viscoelastic damping for Hertz. This avoids the documented
extra contact-radius factor in classic tangential wall forces in LAMMPS
28Mar2023 through Jun2026. Native forces follow the corrected law. Stored
contact energy is a diagnostic under friction/history, not a conserved
Hamiltonian.

[Analytic walls](planar-walls.md), [user wall laws](expression-walls.md)
and [fixed region walls](region-walls.md) provide additional conservative
confinement. Sphere thermostats and pressure control are described in
[sphere dynamics](sphere-contacts.md). Moving normal boundaries,
oscillating walls, curved frictional contacts and additional cohesive/plastic laws remain
separate extensions. [Modular rolling/twisting resistance](granular-resistance.md)
is available through `GranularSDSPlane`; [thermal center scattering](thermal-walls.md)
is available through `ThermalWalls`.
[Material-derived Hertz/DMT planes](material-contacts.md) provide adhesive loading.
[JKR planes](jkr-contacts.md) additionally retain tensile contacts after separation.

Both manuals and source were consulted at LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[wall manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_wall_gran.rst),
`src/GRANULAR/fix_wall_gran.cpp`, `granular_model.cpp`,
`gran_sub_mod_tangential.cpp`,
[gravity manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_gravity.rst)
and `src/fix_gravity.cpp`.
