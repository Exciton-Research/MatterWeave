# Springs tethering or coupling whole-group mass centers

`GroupSpring` applies a radial spring to an unwrapped group mass center,
or couples two group mass centers. Forces are distributed by current
owner masses. It supports directional exclusions, signed stiffness,
nonzero equilibrium distance, minimization, full optional affine work,
JSON runs and exact ensemble continuation.

```python
from matterweave import GroupSpring, evaluate

tether = GroupSpring(.4, point=(0., 0., 0.), rest_length=.8)
coupling = GroupSpring(.4, point=(0., None, .2), rest_length=.8,
                       particles=(0, 1), second_particles=(2, 3))
result = evaluate(state, (coupling,), virial=True)
response = coupling.response(state)
print(response.energy, response.distance, response.force, response.radial_force)
```

With second_particles=None, point is a fixed world anchor and

    delta = C_first - point
    distance = |delta|
    extension = distance - rest_length
    energy = stiffness * extension**2 / 2
    total_force_on_first = -stiffness * extension * delta / distance

With an explicit second group, point is the preferred second-minus-first
center displacement, and

    delta = C_second - C_first - point
    total_force_on_first = +stiffness * extension * delta / distance
    total_force_on_second = -total_force_on_first

A point component of None excludes that axis from distance and force.
Each selected owner receives its group's total force times mass_i/M_group;
accelerations from one group contribution are equal. Groups may overlap,
and an owner receives both contributions. Identical groups cancel all
owner forces, even if the ideal transfer vector is nonzero.

The stiffness is finite and signed, following source conventions;
rest_length is finite and nonnegative. No nearest-image folding is
applied. Group centers use unwrapped primary coordinates. Sphere/body
size, orientation and spin do not enter the restraint, and it supplies
no own-particle torque.

## Selection, response and work

`particles=None` follows all current State owners. Explicit group IDs
must be distinct known integers. An explicit empty group disables the
spring, returning zero energy and forces; coupling requires both groups
to be nonempty. Owner order can change, and current masses are recomputed
each time. Missing selected IDs raise ValueError. The default
max_atoms=1000000 bounds each group and its input sequence.

`response(state)` returns GroupSpringResponse with energy, distance,
extension, force and radial_force. The force is the ideal total transfer
onto the first group before overlap contributions. The radial_force is
the norm of that vector, signed by extension. This reproduces the source
fourth-vector convention, including negative stiffness; it is not the
signed value K*extension in that case. At distance zero the owner and
response forces are zero. With active axes, a nonzero target and stiffness,
the energy has no unique Cartesian gradient exactly at that coincidence.

Default virial_mode='none' excludes the spring from pressure, matching
source fix spring. Use 'position' for sum position_i outer force_i about
the fixed world anchor or preferred displacement. Masked axes and nonzero
preferred offsets can make this tensor nonsymmetric; all nine components
are retained. Native energy always contributes to potential/extended
energy and minimization. Coupled-group forces sum to zero within rounding.
They need not have zero orbital torque when an external preferred vector
or directional projection selects an orientation.

The native style is group_spring:

```json
{
  "style": "group_spring",
  "stiffness": 0.4,
  "point": [0.1, null, 0.2],
  "rest_length": 0.8,
  "particles": [0, 1],
  "second_particles": [2, 3],
  "virial_mode": "position"
}
```

Omit second_particles for tethering. Both potential forms and staged
protocols work. Checkpoints store all parameters and IDs; no input file
or external reference is needed after loading. See the
[Python example](../examples/group_spring.py) and
[runnable JSON](../examples/group_spring.json).

```sh
python3 -m matterweave --input examples/group_spring.json \
  --backend numpy --pressure --checkpoint saved.npz
```

## Source references and intentional numerical differences

References at revision `06428256f980b63d014d81b9ad973a6141976a1b`
(13 Nov 2026):

- [fix spring manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_spring.rst)
- [base implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_spring.cpp)
- [mass-center calculation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp)
- [KOKKOS implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/KOKKOS/fix_spring_kokkos.cpp)

Both source variants replace distance by max(distance,1e-10) in energy
and force. Below that floor their force is not the Cartesian derivative
of their reported constant energy. Native uses the actual distance and
its derivative, with the zero-force convention at exact coincidence.
Separate audits retain this difference. Source also uses the fictitious
zero center of an empty group to generate energy and an ideal force
vector, and can force the nonempty partner of an empty coupling. Native
explicitly disables springs missing either required group.

Source defaults to excluded thermodynamic energy; fix_modify energy yes
includes it. Its scalar is energy, and its four-vector contains the ideal
first-group force and the norm signed by extension. The native response
uses the same vector convention. Both support minimization; native energy
is always included. Source total group masses are cached at init and
refreshed for dynamic groups; native always uses current masses.

Native local mass-center offsets retain collective shifts below the ULP
of a large world center. Factored products/ratios retain finite energies
and owner forces when source squared norms, K*delta prefactors or total
mass overflow. A response's total force may be unrepresentable even when
its distributed owner forces and energy fit: evaluate can succeed while
response raises ValueError. Final unrepresentable distances, energies,
owner forces or requested virial entries raise ValueError. Source-style
force norms use hypot in native, avoiding raw square under/overflow.
KOKKOS was inspected; runtime comparisons use the compiled base style.

The [validation archive](../benchmarks/results/group-spring/README.md)
retains matched source energies, ideal force vectors, owner forces and
trajectories, raw input/output, eleven separate audits, 100-digit formulas,
two closed oscillator limits, a known rest-length minimum and twenty-four
exact ensemble continuations. Unit tests check Cartesian and all nine
affine derivatives including overlapping groups, finite representations,
ID ordering, inactive/empty groups, small radii, mass ranges and staged
JSON continuation after deleting its original file.
