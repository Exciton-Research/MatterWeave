# Atom-to-plane distance impropers

`DistanceImpropers` and `SquaredDistanceImpropers` implement typed atom-to-plane
restraints with analytic forces and all six cell-work components. Topology
rows are `(i,j,k,l,type)`: Python uses particle IDs and JSON uses zero-based
particle rows. In both models, the first atom I is the center and J/K/L
define its reference plane. Plane permutations leave the energy unchanged;
changing the central atom changes the model.

| Class / JSON style | Coefficients | Energy |
| --- | --- | --- |
| `DistanceImpropers` / `distance_impropers` | `(type,K2,K4)` | `K2*d^2+K4*d^4` |
| `SquaredDistanceImpropers` / `squared_distance_impropers` | `(type,K,d0_squared)` | `K*(d^2-d0_squared)^2` |

Coefficients must be finite. Distance coefficients can have either sign,
including a negative quadratic and positive quartic. Squared-distance K
and target are nonnegative. The target is already a squared distance:
native input and LAMMPS import do not square or take its square root.
No angle conversion or implicit factor of one half applies.

```json
{"style":"squared_distance_impropers", "impropers":[[0,1,2,3,1]],
 "coefficients":[[1,0.7,0.2]]}
```

The [runnable example](../examples/distance-impropers.json) supplies a
complete synthetic system. These terms support scalar/NumPy dynamics,
minimization, constraints, point/sphere/body particles, thermal and
pressure controls, protocols and exact checkpoint continuation.

## Source ordering and data import

Native ordering follows the pinned LAMMPS implementation. The
`sqdistharm` manual says the fourth atom is central, while its source
normal is `(K-J) cross (L-K)` and its distance is the projection of
`I-L`: the first atom is central to the J/K/L plane. Native rows and
imported rows retain that implemented first-center geometry. To describe
a fourth-center restraint, explicitly reorder `(I,J,K,L)` to `(L,I,J,K)`.
The same source file lives in the YAFF package, despite the pinned manual
listing MOLECULE. The `distance` manual and source agree on the first center.

Select data-file topology and coefficients explicitly:

```json
{"style":"squared_distance_impropers", "topology":"system",
 "lammps_coefficients":"sqdistharm"}
```

Use `"distance"` with `distance_impropers`. Imported values remain in
their original units. Named improper types and selected topology are
supported. Repeated rows with the same center and any permutation of the
same three plane particles are rejected as duplicates. All selected
types need coefficients. Saved runs embed topology and coefficients.

## Geometry and conservative limits

Minimum-image vectors from I to J/K/L form one coherent central image
environment. The plane uses differences of those vectors. This gives
lattice-translation invariance and an energy whose analytic gradient and
affine work use exactly the same geometry. Use molecular configurations
with mutually consistent bonded images for comparisons to source styles
that independently minimize several plane-edge vectors.

The implementation normalizes plane edges before forming their cross
product and differentiates the normalized plane, including motion of all
three defining particles. Active coincident or collinear plane sites have
no defined plane and are rejected. A disabled term contributes exactly
zero without inspecting its geometry. A central atom on a valid plane is
regular and has zero force. No artificial length or sine clamp is used.

## Independent and source validation

For a plane at z=0 and central height h, the independent energies are
`K2*h^2+K4*h^4` and `K*(h^2-d0_squared)^2`. Central z forces are their
negative h derivatives, and `Wzz=-h*dE/dh`. Fifteen signed-height checks,
including a negative quadratic coefficient, agree within `4.45e-16`.
Unit tests verify every plane permutation, all Cartesian and nine affine
derivatives, momentum/torque conservation, unwrapped images, degenerate
limits, data import and a protocol restart after deleting its files.

The [reproducible benchmark](../benchmarks/results/distance-impropers/README.md)
retains 41 source controls and 861 matched NVE/NVT/NPT frames in orthogonal,
triclinic, partly periodic and open cells, including typed rows, all six
plane permutations and the central-atom audit. Maximum energy, force and
pressure differences are `5.56e-15`, `1.36e-14` and `2.52e-17`.
Independent geometric energies agree within `6.11e-16`. Two timestep
refinements give energy-drift factors `4.000001..4.000027`, and all 65
archived source and finite-particle ensemble continuations are exact.

The ordering audit uses identical coordinates and squared target `0.2`.
The source energy is `0.001120000000000005`, matching the independent
first-center value. The manual's fourth-center geometry instead gives
`0.13552000000000006`; this difference is preserved in the benchmark record.

Both manuals and source were checked at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[distance manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_distance.rst),
[distance source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/improper_distance.cpp),
[squared-distance manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_sqdistharm.rst),
[squared-distance source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/YAFF/improper_sqdistharm.cpp), and
[global improper virial](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/improper.cpp).
