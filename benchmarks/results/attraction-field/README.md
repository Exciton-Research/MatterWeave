# Constant-magnitude attraction validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.attraction_field \
  --lmp /path/to/lmp --out benchmarks/results/attraction-field
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/attraction-field.md).

[results.json](results.json) retains 1728 matched controls and 4716 source
frames, eight separate audits, forty-six independent checks and twelve
exact native ensemble continuations. Largest error divided by
max(1,abs(native)) is 4.441e-16 across force totals, owner positions and
owner forces. Source drag has no energy output; native energy is checked
independently. Raw decks, data, screens, dumps, serialized models and
native/source evaluations are retained.

Static controls hold two snapshots; NVE controls compare nine frames.
The matrix covers point/line/plane targets, all seven nonempty axis
selections, signed/zero magnitudes, two dead zones, full/partial/empty
selections, four finite representations, two dimensions, nonperiodic
orthogonal/tilted cells, orthogonal periodic/unwrapped coordinates and
full-point tilted periodic images. Point-center NVE comparisons do not
establish matching finite-body rotational integration.

Forty-two 100-digit energy/force checks have largest absolute error
8.882e-16. Closed constant-acceleration trajectories at time .08 have
position errors at most 4.441e-16 for dt .01, .005 and .0025. Minimization
enters the known inactive region, giving exactly zero energy and force
in 36 iterations. Native conservative energy/minimization are extensions
to the source force-only fix.

Three numerical audits retain source raw-norm underflow at distance
1e-200, norm overflow at 1e200 and prefactor overflow at distance 1e-160
with magnitude 1e200. Native final energies and forces remain finite.
A tilted full-point example shows source sequential folding selecting a
longer image than native closest-lattice search. A projected tilted
example shows source reintroducing an excluded x force after y-image
folding. Native supports that projection in unwrapped mode and explicitly
rejects the ambiguous tilted projected nearest-image request. Exact
half-box ties retain different equal-distance force directions under
source iterative and native remainder conventions. Another audit retains
the source 16-box target rejection while native computes its periodic
image. Finally, source negative dead zone at coincidence produces
nonfinite forces; native rejects the negative input. All eight audits
remain separate from matched statistics. Nonfinite source JSON entries
are strings; raw screens/dumps remain unchanged.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations preserve
settings, positions, velocities, forces, spin/orientation, energies and
pressure exactly. Unit tests also check all Cartesian and nine unwrapped
affine energy derivatives, six allowed restricted-cell affine derivatives
with nearest full-point images, exhaustive tilted-image candidates,
dead-zone boundaries, input bounds and staged JSON continuation after
deleting its original input. Native periodic image work and source default
excluded external virial are documented separately.
