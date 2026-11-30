# Typed molecular bending laws

[Periodic, shifted, exponential and restricted bending](bending-extensions.md)
adds four further typed laws, with source import and exact continuation.

`CosineSquaredAngles`, `CosineDeltaAngles` and `FourierAngles` add native
typed angle energies, analytic Cartesian forces and six-component cell work.
They run with the standard-library engine, array dynamics, minimization,
constraints, NVT/NPT and exact embedded continuation. No LAMMPS runtime is
needed. Every topology row is `(i,j,k,type)`, with the angle centered on `j`.
Python uses particle IDs; JSON uses zero-based particle rows. Reversed
endpoints describe the same angle and duplicate topology is rejected.

| Class / JSON style | Coefficient row | Energy |
| --- | --- | --- |
| `CosineSquaredAngles` / `cosine_squared_angles` | `(type,K,theta0)` | `K*(cos(theta)-cos(theta0))^2` |
| `CosineDeltaAngles` / `cosine_delta_angles` | `(type,K,theta0)` | `K*(1-cos(theta-theta0))` |
| `FourierAngles` / `fourier_angles` | `(type,K,C0,C1,C2)` | `K*(C0+C1*cos(theta)+C2*cos(2*theta))` |

All native angles are radians, including endpoint equilibrium angles zero
and pi. `K` is finite and nonnegative, including zero for a disabled term;
Fourier C coefficients can have either sign. No extra factor of one half is
applied. All selected types require explicit coefficients; distinct types
may have different laws through composition. A simple input is:

```json
"potentials":[
  {"style":"cosine_squared_angles", "angles":[[0,1,2,1],[3,2,1,2]],
   "coefficients":[[1,0.7,1.8],[2,0.4,2.2]]}
]
```

For LAMMPS data import, use `"topology":"system"` and explicitly match
`"lammps_coefficients":"cosine/squared"`, `"cosine/delta"` or `"fourier"`
to the native model. The first two convert written degrees to radians and
retain K. Fourier coefficients retain their written values. Selecting a
different source convention fails. The imported typed topology, coefficients
and coordinates are embedded before saving a protocol or restart file.

Each arm uses the cell minimum image independently, matching the existing
bonded conventions. Zero-length arms are rejected. Squared and Fourier
energies are smooth functions of the angle cosine, including collinear
limits with exactly zero bending forces. Cosine-delta with interior theta0
has a Cartesian cusp at collinear arms: the force is undefined and native
evaluation rejects it. Endpoint theta0 values have smooth limits.

Away from the cusp, native cosine-delta uses the actual sine from the arm
cross product and differentiates the stated energy without a clamp. The
pinned source clamps `sin(theta)` to 0.001 in its force formula. This makes
its near-collinear force differ from the conservative native derivative;
the source trajectory controls stay outside that region. Native K rejects
negative values even though the source coefficient parser permits them.

## Validation and references

[Archived benchmark](../benchmarks/results/molecular-angles/README.md)
compares 12 controls and 252 frames against unchanged LAMMPS, with two angle
types in orthogonal, triclinic, partly periodic and open cells. Maximum
trajectory force/energy differences are 1.00e-15/2.50e-16. At identical
coordinates, source force differences are below 2.23e-16 and pressure below
3.26e-19. Independent direct angular energies differ by at most 1.67e-16.
Three energy refinements have ratios between 4.0000005 and 4.000034 when
halving dt. Eighteen NVE/NVT/NPT continuations reproduce every saved field
exactly. Tests check analytic torques, Cartesian and affine derivatives,
arbitrary IDs, periodic translations, endpoint limits, the cosine-delta
cusp, invalid input and data-import continuation with source files deleted.

References: LAMMPS manuals
[cosine/squared](https://docs.lammps.org/angle_cosine_squared.html),
[cosine/delta](https://docs.lammps.org/angle_cosine_delta.html),
[fourier](https://docs.lammps.org/angle_fourier.html), and source
`src/MOLECULE/angle_cosine_squared.cpp`,
`src/EXTRA-MOLECULE/angle_cosine_delta.cpp`,
`src/EXTRA-MOLECULE/angle_fourier.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
