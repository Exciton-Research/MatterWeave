# Configuration displacement validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.displacement \
  --lmp /path/to/lmp --out benchmarks/results/displacement
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and conventions](../../../docs/displacement.md).

[results.json](results.json) retains 721 matched transformed source frames,
two separate source audits, thirteen independent checks and twelve exact
native continuations. Maximum position difference is 7.106e-15; finite-body
quaternions match exactly. Raw decks, data, screens, before/after coordinate,
velocity, spin and orientation dumps and native states are retained.

Controls cover translation, materialized per-owner fields, ramps, seeded
random displacement and rotation; lattice spacings, groups, all ramp axis
pairs, tilted cells, unwrapped coordinates, two dimensions, points, spheres,
ellipsoids and mixed slots. Source probes are initialized before observing
the initial state and recreated after transformation. Velocities and world
spin variables remain unchanged. Frame counts include transformed states;
initial dumps are retained separately.

Independent checks use 100-digit Rodrigues matrices, closed ramps and
extreme axis and coordinate units. Native restart checks apply the same
transforms to uninterrupted and continued ensemble snapshots.

The large-axis audit retains source squared-norm overflow: an axis 1e200
produces cosine-scaled offsets instead of a rotation. These erroneous
positions match their closed prediction exactly. The small-axis audit
retains source rejection of a valid axis 1e-200 after squared-norm underflow.
Native scaled normalization returns the same rotation as a unit axis.
