# Group inertia and angular momentum

`inertia_tensor` and `angular_momentum` measure rotation about a selected
group's mass center, including the intrinsic spin of supported finite
particles. They work with point, sphere and ellipsoid states without NumPy
or a force field.

```python
from matterweave import inertia_tensor, angular_momentum

print(inertia_tensor(state))
print(angular_momentum(state, ids=(17, 23, 41)))
print(angular_momentum(state, intrinsic=False))
```

The [executable example](../examples/mass_rotation.py) measures a spinning
two-sphere group or a native JSON state:

```sh
python3 examples/mass_rotation.py --out rotation.json
python3 examples/mass_rotation.py --input examples/snap.json
```

## Definitions and component order

For mass center R and center velocity V, native evaluates

```text
I_ab = sum_i m_i*(|r_i-R|^2*delta_ab - (r_i-R)_a*(r_i-R)_b)
       + sum_i I_intrinsic_i,ab
L = sum_i m_i*(r_i-R) cross (v_i-V) + sum_i L_spin_i
```

The inertia tuple is ordered Ixx, Iyy, Izz, Ixy, Iyz, Ixz, matching
source compute inertia and its group variable. Its last two components
are in a different order from the [gyration tensor](gyration.md).
Off-diagonal inertia components contain the negative coordinate products.
Angular momentum is the laboratory-frame vector Lx,Ly,Lz. Inertia has
mass*length^2 units; angular momentum has mass*length*velocity units.

Coordinates are unwrapped primary positions. No minimum image or extra
periodic copies are applied. The group can span multiple cells; coherent
unwrapped molecule coordinates are the caller's responsibility. Subtracting
V in the cross product leaves the mathematical momentum about R unchanged
and improves its behavior under a common velocity boost.

`ids` selects distinct known particle IDs. Every call recomputes the mass
center from the current positions and actual particle masses. Empty groups
return zero tensors/vectors. A singleton point has zero inertia and orbital
momentum; a singleton finite particle retains its own inertia and spin.

## Intrinsic finite-particle contributions

By default intrinsic=True includes the parallel-axis terms:

- A sphere contributes `(2/5)*mass*radius^2` to each diagonal and its own
  moment times angular velocity to L.
- An ellipsoid with semiaxes a,b,c has body-frame principal moments
  `mass*(b^2+c^2)/5`, `mass*(a^2+c^2)/5` and
  `mass*(a^2+b^2)/5`. Its body-to-space quaternion rotates this diagonal
  tensor into the laboratory frame. Its stored world angular momentum is
  added directly to L.
- Zero-semiaxis point slots in a mixed ellipsoid state contribute zero
  intrinsic inertia and spin.

`intrinsic=False` keeps only the point-center orbital terms. This is useful
when comparing translational angular-momentum removal, whose source
convention omits finite spin even though source inertia/angmom measurements
include it. These functions support the finite particle representations
available in State; source line, triangle, superellipsoid and body-shape
storage are separate representations.

## Numerical limits

Coordinates and relative velocities are scaled before their products and
weighted sums use accurate summation. Products of mass, distance and
velocity use separate mantissas and exponents, avoiding unnecessary
intermediate overflow. Tests cover independent mass, length and velocity
scales from 1e-50 to 1e50, plus a large-mass/small-distance case whose
physical inertia remains finite.

Default max_atoms=1000000 bounds the selected population. Invalid groups,
limits or intrinsic flags fail clearly. Total mass, relative coordinates,
velocities and requested moments must be finite and representable. These
are instantaneous measurements; no additional mutable analysis state is
needed for trajectory or checkpoint continuation.

## Source references and validation

Conventions were checked against the pinned
[inertia manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_inertia.rst),
[angular momentum manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_angmom_chunk.rst),
[group-variable manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/variable.rst),
[inertia implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_inertia.cpp)
and [group reductions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp).
Finite intrinsic terms follow the source changes of 2 Sep 2026.

The [benchmark](../benchmarks/mass_rotation.py) retains data, source decks,
screen output, measurements and
[results](../benchmarks/results/mass-rotation/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.mass_rotation --lmp /path/to/lmp \
  --out benchmarks/results/mass-rotation
```

Controls cover unequal masses, points, rotating spheres, oriented
ellipsoids, mixed point/body slots, groups and orthogonal/skew/unwrapped
cells. Independent 100-digit point moments, closed finite-shape formulas,
L=I*omega and kinetic energy=omega.L/2 verify the definitions. Continued
point, sphere and body trajectories in NVE, NVT, NPT and Langevin retain
identical group measurements after exact restart.
