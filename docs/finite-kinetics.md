# Finite-particle temperatures and kinetic tensors

`finite_kinetics` analyzes selected sphere or ellipsoid State snapshots,
including mixed ellipsoid/point slots. It combines selected translational
and intrinsic spin energies; mode='rotate' reports spin alone. It does not
alter state, integrate motion or configure a thermostat.

```python
from matterweave import finite_kinetics

total = finite_kinetics(state, remove_com=True)
spin = finite_kinetics(state, mode='rotate', ids=(0, 2))
print(total.temperature, spin.rotational_energy, total.tensor)
```

All tensor orders are xx,yy,zz,xy,xz,yz, without the energy factor 1/2.
The translational tensor is sum(m*u outer u). Explicit per-owner bias,
remove_com and axes follow [kinetic analysis](kinetic-analysis.md).
The rotational tensor uses the physical world-frame symmetric product
sum((L outer omega + omega outer L)/2). Its trace is twice the intrinsic
rotational energy. For a sphere I=2*m*R**2/5 and L=I*omega. For an ellipsoid,
body principal moments are m*(b*b+c*c)/5 and cyclic permutations;
body angular momentum is obtained from the quaternion and world L.

The result retains translational_energy, rotational_energy, their sum,
temperature, degrees_of_freedom, both separate tensors and their total
tensor. It additionally retains source_tensor for direct source comparison.
For spheres this equals tensor. For ellipsoids the actual source vector
combines world translational components with body rotational components:

```text
I0*w0*w0, I1*w1*w1, I2*w2*w2,
I0*w0*w1, I1*w0*w2, I2*w1*w2
```

These are the expressions in source, including its particular off-diagonal
inertia factors. They are not a physical world-frame tensor for a general
orientation. Both traces give the same energy within numerical roundoff.
The separate source vector makes this convention explicit instead of
silently presenting it as world-frame stress.

## Degrees of freedom and dimensions

dimension=3 gives three spin degrees per finite particle; dimension=2 gives
one. Point slots have no spin. All mode additionally counts selected
translational axes per owner. Default extra_dof is dimension in all mode
and zero in rotate mode. Explicit constraint_dof is subtracted unchanged,
including in rotate mode, following source. A full selection can infer
State.removed_dof; a constrained partial selection requires its own count.
Empty groups have zero energy, DOF and temperature. Zero DOF gives zero
temperature while retaining moments; negative nonempty DOF is rejected.
Temperature is twice selected energy divided by DOF and boltzmann.

Two dimensions use only x/y translation and world z spin. Planar sphere
analysis ignores supplied transverse omega components. Bodies must have
planar orientations and z-only angular momentum; otherwise native rejects
the request. Source counts planar DOF but still sums all stored velocity
and spin components, relying on its surrounding simulation to keep them
planar. Matched planar controls explicitly satisfy this requirement.
Moments remain those of 3D spheres/ellipsoids, rather than disks/ellipses.

Native supports mixed ellipsoid/point selections. Source temp/asphere
requires every selected owner to be finite; its matched mixed-slot control
selects only finite owners. Source temp/sphere can represent radius-zero
points; native sphere State currently requires strictly positive radii.

The default max_atoms=1000000 bounds selected owners. Rotational products
and ratios use binary exponents so avoidable square/division overflow does
not destroy finite moments. Rotation-only observations do not require
unused translational kinetic moments to fit. Every reported result must
be representable; invalid or nonfinite results raise ValueError.

## Source references and reproducible validation

Conventions were checked against pinned manuals
[temp/sphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_sphere.rst),
[temp/asphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_temp_asphere.rst)
and implementations
[sphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_temp_sphere.cpp),
[asphere](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/ASPHERE/compute_temp_asphere.cpp).
The sphere KOKKOS variant has the same scalar squared-spin convention;
there is no separate asphere suffix implementation.

```sh
PYTHONPATH=. python3 -m benchmarks.finite_kinetics --lmp /path/to/lmp \
  --out benchmarks/results/finite-kinetics
python3 examples/finite_kinetics.py --mode rotate
```

The [benchmark](../benchmarks/finite_kinetics.py) retains raw decks, data,
screens and [results](../benchmarks/results/finite-kinetics/results.json).
Source controls cover spheres, ellipsoids, mixed finite selections, groups,
all/rotation-only modes, COM/partial/ramp bias, explicit extra DOF and two
dimensions. Scalar temperatures and all six source vector entries are
compared together. Independent checks use 100-digit quaternion/inertia
world products, closed sphere limits, reciprocal mass/spin units and
point/body energy additivity.

A separate audit preserves source scalar overflow from squaring omega
before multiplying a small inertia. Source's differently ordered tensor
entries remain finite and match native. Native temperature remains finite.
