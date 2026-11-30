# Mass centers and gyration shape

`center_of_mass`, `center_of_mass_velocity` and `gyration` measure a whole
system or an explicit particle group using its actual masses. They need
neither a force field nor NumPy.

```python
from matterweave import center_of_mass, center_of_mass_velocity, gyration

print(center_of_mass(state), center_of_mass_velocity(state))
shape = gyration(state, ids=(17, 23, 41))
print(shape.radius, shape.tensor, shape.eigenvalues)
print(shape.asphericity, shape.acylindricity, shape.relative_anisotropy)
```

The [example](../examples/gyration.py) measures a six-site axis cloud or
coordinates from a native JSON input:

```sh
python3 examples/gyration.py --out gyration.json
python3 examples/gyration.py --input examples/snap.json --ids 0,2
```

## Mass weighting and unwrapped coordinates

For selected mass M and mass center R, the tensor is

```text
R = sum_i m_i*r_i / M
G_ab = sum_i m_i*(r_ia-R_a)*(r_ib-R_b) / M
Rg = sqrt(trace(G))
```

Tensor order is xx, yy, zz, xy, xz, yz. Radius has length units, tensor
components have squared length units, and mass is the selected total.
Center velocity is the mass-weighted laboratory-frame velocity. An empty
group has zero center, velocity, mass, radius and moments.

Coordinates are the state's unwrapped positions. No minimum image or
additional periodic copies are applied. Source comparisons preserve the
corresponding image flags. Translating the entire group leaves its shape
unchanged; translating only one particle by a cell vector changes the
unwrapped shape. Prepare a physically coherent unwrapped molecule before
measuring a molecule that crosses a periodic boundary.

`ids` requires distinct known particle IDs. Returned `Gyration.ids` lists
the selected IDs in primary state order. Its fields are mass, center,
radius, tensor, eigenvalues, asphericity, acylindricity and
relative_anisotropy. `shape` combines the three eigenvalues and the three
shape measures. Finite radii, semiaxes and orientations do not contribute;
these are positional moments of particle centers, as in source gyration.

## Principal values and shape measures

Eigenvalues are returned in descending order, l1>=l2>=l3, matching the
source shape vector. A symmetric Jacobi calculation works on a normalized
tensor without an array dependency. Default eigen_tolerance=1e-12 sets
values strictly smaller than that fraction of l1 to zero before computing
shape parameters, matching the source's 30 Sep 2026 convention. Setting
zero retains all positive resolved values. Negative roundoff residues of
the positive semidefinite tensor are zeroed.

```text
asphericity b = l1 - (l2+l3)/2
acylindricity c = l2-l3
relative anisotropy k = 3*sum_i (li/sum(l)-1/3)^2/2
```

The last expression is algebraically equivalent to the source
`1.5*sum(li^2)/sum(li)^2-0.5`, with better behavior near isotropic shapes
and at extreme length units. b and c have squared length units. k is
dimensionless and bounded between zero and one: an isotropic axis cloud
has zero, a straight line has one. The tensor trace and radius retain all
resolved Cartesian moments, including small principal moments removed
from the shape report by eigen_tolerance.

For an empty, singleton or coincident group, native defines all shape
measures as zero. Source reports nonfinite anisotropy from zero divided
by zero. Source squared principal values can also overflow or underflow
when all ordinary moments remain representable; native computes
anisotropy from dimensionless ratios. Separate audits retain both cases.

## Numerical limits

Masses are normalized before weighting and sums use accurate summation.
The center calculation uses offsets from an input point when possible,
preserving small differences on large common translations. Tensor
coordinates are scaled before their products. Uniform length and mass
changes through 1e-100 to 1e100 preserve the expected dimensional laws
in the tests. Ratios from a very light, distant outlier also retain its
resolved contribution.

Default max_atoms=1000000 bounds the selected population. Invalid groups,
limits or eigenvalue tolerances fail clearly; eigen_tolerance must be in
[0,1). Total mass, displacements and returned moments must be finite and
representable. Very small squared moments can round to zero. These
utilities inspect the current masses and selected IDs on every call,
including after a trajectory or checkpoint continuation.

## Source references and validation

Conventions were checked against the pinned
[mass-center manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_com.rst),
[gyration manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_gyration.rst),
[shape manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_gyration_shape.rst),
[group reductions](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/group.cpp),
[tensor implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_gyration.cpp)
and [shape implementation](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_gyration_shape.cpp).

The [benchmark](../benchmarks/gyration.py) stores source inputs, output,
native moments and [results](../benchmarks/results/gyration/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.gyration --lmp /path/to/lmp \
  --out benchmarks/results/gyration
```

Controls cover diagonal and planar clouds, unequal masses, groups,
orthogonal/skew cells and explicit unwrapped images. Independent 100-digit
moments, analytic principal values and NumPy eigenvalues check the result.
Tests additionally cover rotations, large translations, small principal
values and mass/length scaling. Point, sphere and body trajectories in
NVE, NVT, NPT and Langevin reproduce group moments and center velocities
exactly after checkpoint continuation.
