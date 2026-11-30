# CVFF and inversion improper laws

`CVFFImpropers`, `UmbrellaImpropers` and `FourierImpropers` provide native
typed energies, analytic forces and cell work. Each topology row is
`(i,j,k,l,type)`. Python uses particle IDs, while JSON uses zero-based
particle rows. Every selected type requires explicit coefficients.

| Class / JSON style | Coefficient row | Energy |
| --- | --- | --- |
| `CVFFImpropers` / `cvff_impropers` | `(type,K,d,n)` | `K*(1+d*cos(n*phi))` |
| `UmbrellaImpropers` / `umbrella_impropers` | `(type,K,omega0)` | `K*(1-cos(omega))` for omega0 zero; otherwise `K*(cos(omega)-cos(omega0))^2/(2*sin(omega0)^2)` |
| `FourierImpropers` / `fourier_impropers` | `(type,K,C0,C1,C2[,all])` | `K*(C0+C1*cos(omega)+C2*cos(2*omega))`, optionally summed over three axes |

K is finite and nonnegative; Fourier C coefficients may have either sign.
Angles use radians. CVFF requires integer d equal to -1 or +1 and integer
n from 0 through 6. Multiplicity zero is a constant, including a fully
collinear configuration. The pinned source implements n=5 even though its
manual's allowed-value list omits it. No implicit factor of one half is
added to K. Umbrella omega0 is at least zero and less than pi; pi is
excluded because the nonzero-target formula divides by `sin(omega0)^2`.
Coefficients whose resulting stiffness exceeds the finite range fail.

```json
{"style":"umbrella_impropers", "impropers":[[0,1,2,3,1]],
 "coefficients":[[1,0.7,0.4]]}
```

The [runnable example](../examples/molecular-impropers.json) supplies all
coordinates, masses, velocities and coefficients explicitly. These
molecular terms work through the scalar/NumPy engines, minimization,
supported constraints, nuclear thermal/pressure control and saved
continuation.

## Geometry and atom order

CVFF phi is the plane dihedral between IJK and JKL, using the same signed
plane geometry as native Fourier torsions; the cosine law is invariant
under complete reversal. It does not require bonds to exist along the
four listed particles. Undefined bond planes are rejected for a nonconstant
term. Constants and disabled terms require no angular geometry.

Umbrella and Fourier inversion instead use I as the center, J/K as the
plane atoms and L as the axis atom. Define minimum-image arms
`a=r_J-r_I`, `b=r_K-r_I`, `c=r_L-r_I`, their unit vectors, and
`normal=unit(a cross b)`. The retained source convention is

```text
t = normal dot unit(c)
sigma = -1 if unit(c) dot (unit(a)+unit(b)) > 0, else +1
cos(omega) = sigma*|normal cross unit(c)|
```

This hemisphere convention permits omega from zero through pi and
retains the source bisector choice. Exchanging J and K preserves the
single-axis energy; reversing the entire quadruplet changes its center
and generally changes its energy. Native input retains the written
center/axis order. Exact duplicates, reversed CVFF duplicates and J/K
exchanges of an inversion row are rejected.

Fourier `all` defaults to integer one, matching the source. It sums the
three ordered axis choices `(I,J,K,L)`, `(I,L,J,K)` and `(I,K,L,J)`.
Integer zero evaluates only the written choice. The sum is not averaged.
All arms use the existing nearest-image bonded convention. Zero-length
arms or an undefined plane fail for a geometry-dependent term.

## Conservative limits and source clamps

The hemisphere convention can be discontinuous when the axis crosses
the in-plane bisector boundary while retaining a nonzero projected
length. Native evaluation rejects the exact boundary when the energy
contains a term linear in `cos(omega)`. At a perpendicular axis, that
linear term also has no unique Cartesian force. The corresponding cusp
is rejected. A trajectory must remain in its defined branch.

Even functions of `cos(omega)` have a smooth polynomial limit there.
In particular, umbrella omega0 equal to pi/2 and Fourier C1 equal to zero
evaluate their complete limits without choosing a hemisphere. Disabled
terms and constant Fourier energies remain defined without a plane.
The near-planar zero-target umbrella energy uses a cancellation-resistant
form. Analytic forces retain the actual geometric sine rather than a
force-denominator clamp.

The source umbrella/Fourier implementations clamp the transverse sine
to 0.001, then use that clamped value in both energy and force expressions.
Their resulting near-perpendicular force need not differentiate the
reported plateau energy. The source also clamps short plane/axis lengths.
Native differentiates the stated unclamped energy and rejects undefined
geometry. Matched source trajectories stay outside these regions; three
raw same-coordinate clamp controls are archived separately. Source CVFF
also clamps near-collinear bond-angle sines; native keeps the full torsion
derivative when both planes are defined. Native K rejects negative values,
and signs/flags follow the documented choices, even where source parsing
is more permissive.

## Data import and saved models

Set `"topology":"system"` and explicitly select
`"lammps_coefficients":"cvff"`, `"umbrella"` or `"fourier"` for the
matching native class. Selecting a different convention fails. CVFF sign
and multiplicity retain integer values; umbrella degrees become radians;
Fourier coefficients and its optional all flag retain their source values.
Named improper types are supported by the
[data-file label maps](type-labels.md).

Imported topology, numeric types, coefficients and coordinates are
expanded before saving protocols or checkpoints. Restart does not reopen
the source files. No extra integration state or checkpoint format is
needed for these conservative interactions.

## Validation and references

The [finished benchmark](../benchmarks/results/molecular-impropers/README.md)
compares 100 controls and 2100 frames against unchanged source, spanning
both CVFF signs and all seven implemented multiplicities, four umbrella
targets, both Fourier all flags, even Fourier limits, mixed improper types
and orthogonal/triclinic/partly periodic/open cells. Maximum force/energy
differences are `4.84e-14` / `3.11e-15`. Independent direct angular energies
agree within `1.12e-15`; three NVE refinements give drift ratios
`3.99983` through `4.00012`. All 106 benchmark continuations are exact.
Tests independently check angular torques, Cartesian/nine affine
derivatives, original IDs, periodic translations, center order, constants,
smooth even limits, singular branches, constrained inversion minima and
typed import followed by deleted-file protocol continuation.

References: LAMMPS manuals
[CVFF](https://docs.lammps.org/improper_cvff.html),
[umbrella](https://docs.lammps.org/improper_umbrella.html),
[Fourier](https://docs.lammps.org/improper_fourier.html), and implementations
`src/MOLECULE/{improper_cvff,improper_umbrella}.cpp` and
`src/EXTRA-MOLECULE/improper_fourier.cpp`, revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026). The umbrella
manual cites Mayo, Olafson and Goddard III, J. Phys. Chem. 94, 8897-8909
(1990).
