# Nonlocal MDR plastic sphere contacts

`MDRContact` / `mdr` implements the mechanically derived contact response
for a homogeneous collection of elastic-plastic spheres. All contacts on
a particle contribute to its volume, free surface area, confinement and
apparent radius. Radius growth can create secondary particle contacts.
Three-particle screening reduces contacts obstructed by another sphere.

The [complete example](../examples/mdr.json) compresses two spheres against
a fixed plane. Their initial transverse gap closes as their radii grow.

```python
from matterweave import MDRContact

contacts = MDRContact(
    young=1000., poisson=.25, yield_stress=2., surface_energy=.01,
    bulk_trigger=.5, normal_damping=.3, damping_type=1,
    tangential_stiffness=50., tangential_damping=.5, friction=.4,
    rolling=(.1,.02,.1), twisting=(.1,.02,.1),
    walls=(("z",0.,"lower",None,(0.,0.,0.)),),
)
```

Use `State.radii` and `angular_velocities`, or their run-file equivalents.
Units must be consistent: `young` and `yield_stress` are stresses,
`surface_energy` is energy per area, and lengths use the particle coordinate
unit. The plane entries contain axis, position, side, surface energy and
tangential wall velocity. `None` inherits the particle surface energy.
`lower` confines particle centers above the plane; `upper` confines them
below it. All centers must remain inside their confining planes. Periodic
lattice translations must be tangent to every plane.

## Material and force law

The elastic moduli are

```text
Eeff = young/(1 - poisson**2)
G = young/(2*(1 + poisson))
kappa = young/(3*(1 - 2*poisson))
```

Both `young` and `yield_stress` must be positive; `0 <= poisson < .5`.
The source permits zero yield stress and Poisson ratio `.5`, but those
choices make its plastic partition or bulk modulus singular. Native
evaluation rejects these endpoints. Surface energy and normal damping
are nonnegative, and `bulk_trigger` lies between zero and one.

For each side of a particle contact, an imaginary rigid flat partitions
the apparent overlap using the geometric intersection at maximum overlap
and the saved plastic displacements. Side zero belongs to the larger
particle ID. The two side forces are averaged. A wall uses one side and
the source's large-deformation wall multiplier.

The yield pressure is `Y*(1.75*exp(-4.4*delta_max/R) + 1)`. The elliptical
indenter has `A=4R`, `B=2R` before yield. Plastic loading changes these
dimensions through the maximum contact radius and yield pressure, with
the finite-body displacement correction used by the source. Its elastic
foundation gives

```text
t = delta_elastic/A
F = Eeff*A*B/4 * [acos(1-2*t) - (2-4*t)*sqrt(t-t*t)]
```

A small-displacement series preserves the Hertz limit without subtracting
nearly equal terms. Adhesive unloading retains the tensile contact radius.
Native evaluation brackets the critical radius and stable detachment root;
the source uses a closed cubic expression and Newton iteration. This
avoids iteration outside the real ellipse domain. Saved adhesive radii
follow the same loading, retained-contact and shrinking-contact branches.

Each particle's free-area fraction determines whether displacement enters
the MDR branch or a bulk elastic branch. Area-weighted mean surface
increments couple every contact on the particle. Plastic-volume balance
updates the apparent radius using the source's ten-step smoothing and
radius-growth limit. Geometry, contact detection and spin inertia use the
new radius on the same force step. Angular velocity is held through the
radius update, followed by the final torque kick with the new inertia.

For each contacting triangle, the most widely separated pair receives
`1/(1 + exp(-50*(angle/pi - .5)))` as its obstruction penalty. Penalties
sum over obstructing particles. Their force/area weight is `max(1-p,0)`.
Screening uses current radii and minimum-image contact geometry; the sum
of the two largest radii must fit within half each periodic face spacing.

`damping_type=1` scales the dashpot with the saved MDR contact stiffness
and reduced mass. Type `2` uses a velocity dashpot when that stiffness
is nonzero. Sliding supports `linear_history` and `mindlin`; rolling
uses SDS, and twisting uses SDS or `"marshall"`. Their memory and torque
arms follow the existing [modular resistance laws](granular-resistance.md).

## State, diagnostics and continuation

Use one `MDRContact` containing all walls. Its homogeneous material shares
particle memory across every contact. Combining it with another contact
model is rejected. Ordinary external forces and charge models can coexist.
Cartesian walls retain optional tangential velocity.
[Single-surface region walls](mdr-regions.md) add arbitrary planes, spheres,
open cylinders and prescribed translation. [Multi-face confinement](mdr-facets.md) adds blocks, prisms and cylinder
caps with stable histories. [Rigid rotation](mdr-rotation.md) uses the
actual contact-point wall velocity. [Boolean boundaries](mdr-boolean.md) add
exposed nested surfaces and independent child motion.
[Variable-radius surfaces](breathing-regions.md) add spherical and cylindrical
deformation. Further deformations and
heterogeneous MDR materials remain outside this implementation.

The normal response is plastic, adhesive and history dependent. Native
evaluation reports zero potential energy, matching LAMMPS `pair granular`;
it also omits the friction spring energies from the total for this model.
There is no claimed conservative total-energy invariant. Pair forces
contribute the complete upper/lower virial; fixed wall forces contribute
no global pressure virial, following the source convention.

`contacts.particle_properties(state)` returns saved properties keyed by
particle ID. They include original radius `Ro`, geometric/elastic volumes
`Vgeo` and `Velas`, free-area fraction `psi`, contact area `Acon1`, mean
normal stresses `sigmaxx/sigmayy/sigmazz`, and radius-growth accumulators.
With array frames, the same values are in self rows of `contact_history`:
the eighteen values after the row header follow
`matterweave.mdr.PROPERTIES`. Pair rows contain seven friction springs,
then twenty-seven MDR values. Self rows additionally embed each wall's
spring and normal history. A format marker and model-specific validation
protect this extended memory.

Checkpoints embed the model, particle properties, all contact/wall memory,
current radii, velocities, force/torque phase and bath variables. Existing
sphere checkpoint formats already carry these data, so their version
numbers and historical readers remain unchanged. Standard-library scalar
integration and NumPy sphere frames support the same model. NVE, NVT,
Langevin `omega`, NPT and staged protocols retain exact continuation.
For manual force stepping, apply both `Evaluation.updated_radii` and
`Evaluation.contact_history` to the next immutable `State`. The built-in
integrators perform these updates at the appropriate force phase.

## Reproducible validation

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mdr --lmp /path/to/lmp --out /tmp/mdr-results
python3 -m unittest tests.test_mdr -v
```

The [archived benchmark](../benchmarks/results/mdr/README.md) includes
sixteen matched source trajectories and five cyclic loading controls.
It checks both damping laws, both sliding laws, rolling/twisting,
adhesion, unequal radii, obstruction screening, secondary contacts,
bulk response and simultaneous confinement by six walls. All eighteen
particle properties are compared alongside force, torque, radius and
pressure. Forty-eight saved trajectories continue exactly. Periodic controls
distinguish actual obstructing triangles from loops that wind around the cell.

Independent numerical integration of the elastic foundation checks the
integrated contact force. An independently integrated elastic energy for
equal spheres checks second-order timestep refinement in the elastic
limit. Further unit tests cover the vanishing-overlap Hertz limit,
prescribed adhesive roots, particle-order permutations, current-radius
spin kicks, frozen bulk measurements, invalid memory and a deleted-file
staged restart.

## Manual and source references

Conventions use LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b`:

- [MDR normal model](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/granular_normal_models.rst)
  and [MDR damping](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/granular_damping_models.rst).
- `src/GRANULAR/gran_sub_mod_normal.cpp`, `gran_sub_mod_damping.cpp`,
  `granular_model.cpp`, `fix_granular_mdr.cpp` and `fix_granular_mdr.h`.
- `src/GRANULAR/pair_granular.cpp`, `fix_wall_gran_region.cpp` and
  `src/fix_nve_sphere.cpp` for energy, wall and spin conventions.
