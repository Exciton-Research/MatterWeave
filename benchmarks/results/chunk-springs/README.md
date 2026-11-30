# Captured chunk mass-center spring validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_springs \
  --lmp /path/to/lmp --out benchmarks/results/chunk-springs
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/chunk-springs.md).

[results.json](results.json) retains 1092 matched controls and 3696 source
frames, six separate audits, forty independent checks and twelve exact
native ensemble continuations. Largest error divided by max(1,abs(native))
is 5.685e-15 across positions, forces and spring energy. Raw decks, data,
screens, before/after or trajectory owner dumps, serialized models and
native/source evaluations remain available.

Static controls compare initial/corrected snapshots; NVE controls compare
nine frames. Cases include finite representations, zero/gapped labels,
groups, empty chunks, signed stiffness, chunk/owner shifts, two dimensions
and tilted/unwrapped cells. Source nchunk once and ids once match captured
native membership. Source point-center NVE establishes COM/force agreement,
without claiming agreement of finite-body rotational trajectories. Empty
fix-group controls preserve the source convention that chunk/COM computes,
rather than the fix's own group, determine force recipients.

Thirty-six 100-digit checks have largest absolute discrepancy 1.163e-16.
The retained per-case force bound is four geometry ULPs times abs(K),
accounting for separately rounded captured/current centers. Closed COM
oscillators at time .08 have position errors 4.740e-9, 1.185e-9 and
2.963e-10 at dt .01, .005 and .0025, demonstrating second-order convergence.
A fixed-reference minimization reaches energy 1.692e-22 and force norm
8.313e-12 in 102 iterations, against the known zero-energy minimum.

Separate audits preserve source loss of COM displacement 1/512 near
origin 2**45 (native energy 1/524288); squared-displacement energy loss
at reciprocal length/stiffness scales 1e-200/1e200; overflow of K*delta
before division by chunk mass; and dimensional total-mass overflow.
At K=1.7e308 and delta=1.1, native energy remains about 1.0285e308 and
each equal-mass owner force about -9.35e307, while source forces overflow.
Nonfinite source JSON values are strings; raw screens/dumps are unchanged.

The final lifecycle audit leaves variable chunks at their default every
schedule. Source spring/chunk locks them before initial setup, retaining
Nchunk=0 and an inactive spring. Native explicitly captures valid groups.
uninitialized-source files in the first positive-stiffness control retain
the earlier direct setup attempt; the dedicated audit reproduces it with
explicit chunk-count output. A zero-tilt-style-screen.txt in the large-box
energy audit preserves an unrelated source processor-grid failure; ordinary
orthogonal source data omit the zero-tilt line. Neither setup failure enters
matched statistics.

Twelve point/sphere/body NVE/NVT/NPT/Langevin continuations retain original
references, positions, velocities, forces, spin/orientation, energies and
pressure exactly. Position virials are checked independently through all
nine affine derivatives; source comparisons use its excluded external
virial convention. Unit tests also verify staged JSON capture and restart
after deleting the source file, without recapturing a later mass center.
