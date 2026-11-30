# Cossq and ring validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE and
EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cosine_impropers --lmp /path/to/lmp --out /tmp/cosine-improper-results
```

[Results](results.json) retain 48 matched source controls, 264 frames and
42 exact native continuations. Each case retains its data, deck, dump and
raw thermo JSON. Dynamic cases retain midpoint checkpoints. Five separate
source decks audit vector geometry and the small-sine force convention.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.00e-15 |
| Force | 4.27e-14 |
| Potential energy | 3.20e-14 |
| Pressure tensor | 5.04e-17 |

Matched controls apply no force, energy or pressure correction. Six
profiles cover ordinary/zero/half-pi cossq phases and ordinary/zero/signed
ring coefficients. NVE/NVT/NPT, orientation scans, orthogonal/tilted/partial
cells and wound geometry are included. Twenty-four additional native
point/sphere/body ensembles include Langevin. NVE energy drift ratios
approach four for both models.

Thirty independent 80-digit energy checks use normalized vector geometry;
maximum error is `1.78e-15`. Unit tests additionally check all Cartesian
and affine derivatives, zero isotropic work, ring neighbor permutations,
distinct ring centers, pair-vector symmetries and checkpoint persistence.

The cossq source energy depends on two bond vectors. Translating the
second pair together changes the plane cosine from `-.8631813` to
`-.6288973` while its energy remains `.00758268300815682`, matching native
behavior. The small-sine audit gives source work `-.00250481843` versus
native `-.25106975482`; native agrees with its energy derivative within
`1.69e-10`. Source files and raw outputs are unchanged. See
[equations and conventions](../../../docs/cosine-impropers.md).
