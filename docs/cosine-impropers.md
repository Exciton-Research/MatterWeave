# Pair-vector and ring impropers

`CosineSquaredImpropers` / `cosine_squared_impropers` implements the
actual source `improper_style cossq` geometry:

```text
a = minimum_image(xj-xi)
b = minimum_image(xl-xk)
theta = angle(a,b)
U = .5*K*cos(theta-chi0)^2
```

Improper rows are `(i,j,k,l,type)` and coefficients are `(type,K,chi0)`.
Native reference angles use radians. This is an angle between two bond
vectors. The source manual describes a plane-plane improper angle, but
the inspected implementation computes the vector angle above. The native
model follows that implementation. Translating both k and l together
leaves the interaction unchanged even when the plane-plane angle changes.

The two pair force couples are analytic and conserve linear and angular
momentum. Stable cosine/sine formulas avoid angle subtraction near special
orientations. Zero, half-pi and pi reference limits admit stationary
collinear vectors. Other nonstationary collinear cases are Cartesian
cusps and fail explicitly. Zero-length active vectors also fail.

`RingImpropers` / `ring_impropers` implements source `improper_style ring`:

```text
ui = unit(minimum_image(xi-xj))
uk = unit(minimum_image(xk-xj))
ul = unit(minimum_image(xl-xj))
D = -(ui.uk + ui.ul + uk.ul) - 3*cos(theta0)
U = K*D^6/6
```

Rows have the same format; coefficients are `(type,K,theta0)`, with native
radians. The second atom is central, and its three neighbors are
interchangeable. Source uses an incoming vector and an outgoing vector
for each angle, giving the minus signs in D. Thus a source theta0 of
approximately 70.5 degrees corresponds to outgoing central-arm angles of
approximately 109.5 degrees when all three are equal. Analytic gradients
include all three coupled angles, including collinear limits. Nonzero
central arm lengths are required.

Both models accept signed finite coefficients. Zero strength is inactive.
Full analytic cell work has zero isotropic trace because the energies
depend only on directions. Topology validation rejects duplicate
equivalent interactions while preserving distinct ring centers.

## Inputs and continuation

The [cossq example](../examples/cosine-squared-impropers.json) and
[ring example](../examples/ring-impropers.json) import topology and source
coefficient rows. Source `cossq`/`ring` coefficients are `type K target`,
with the target converted from degrees. Both JSON forms accept explicit
or imported rows and selected topology types. Embedded parameters preserve
continuation after source files are removed. Point, sphere and triaxial
body particles support NVE/NVT/NPT/Langevin and exact checkpoint restart.

## Validation and references

The [benchmark](../benchmarks/cosine_impropers.py) and
[archived results](../benchmarks/results/cosine-impropers/README.md) retain
48 matched controls, 264 source frames and 42 exact native continuations.
Cases cover ordinary/zero/half-pi targets, signed ring strengths,
orientation scans, NVE/NVT/NPT, tilted/partial cells and wound geometry.
Thirty independent 80-digit normalized-vector energy checks have maximum
error `1.8e-15`. Tests verify every Cartesian and affine derivative, pair
symmetries, ring neighbor permutations, distinct centers, cusp handling,
coefficient imports and deleted-input protocols.

Two unchanged source controls isolate the cossq geometry convention: the
plane cosine changes from `-.8631813` to `-.6288973` while source/native
energies remain `.00758268300815682`. Three further decks reproduce the
source sine floor near collinearity: raw work `-.00250481843` versus native
`-.25106975482`, whose energy derivative agrees within `1.7e-10`. Matched
controls use raw source energy, force and pressure without corrections.
No parent source is changed.

Both manuals and implementations were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`:
[cossq manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_cossq.rst),
[source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/improper_cossq.cpp),
[ring manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/improper_ring.rst),
and [source](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-MOLECULE/improper_ring.cpp).
