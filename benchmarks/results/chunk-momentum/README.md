# Chunk momentum correction validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.chunk_momentum \
  --lmp /path/to/lmp --out benchmarks/results/chunk-momentum
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/chunk-momentum.md).

[results.json](results.json) retains 960 matched controls and 1920 source
before/after frames, six separate audits, 34 independent checks and twelve
exact native ensemble continuations. Largest owner-velocity absolute
error is 1.310e-15. The independent 100-digit projection error is at most
5.552e-17, with rescale relative error at most 2.221e-16.
Raw decks, data, screens, owner velocity/spin dumps and diagnostics remain
available.

Controls cover all/partial/empty groups, zero labels, different partitions,
linear component masks, angular projection, per-chunk rescaling, finite
representations, two dimensions and orthogonal/tilted/unwrapped cells.
Source positions are not integrated; one end-of-step correction supplies
the second frame. Rescaled matched controls use populated groups with
positive residual chunk energies. Degenerate rescaling cases are retained
as separate audits rather than included in matching statistics.

Two audits reproduce the pinned chunk fix's ke_chunk_new[0] gate. An empty
first chunk disables restoration in a later populated chunk. A positive
first chunk and zero-residual later chunk produce three nonfinite source
velocity components. Native restores each chunk independently and leaves
zero residuals at zero. Three further audits preserve unit-dependent
near-line angular branches at length scales .1, 1 and 10. The last audit
preserves source overflow of an energy ratio before its finite square root.
Nonfinite source JSON values are strings; raw output is unchanged.

Independent checks use 100-digit inertia inversion, projection and
energy-restoring factors for two full-rank chunks, all eight linear masks
and both angular/rescale options. Extreme energy-ratio checks include an
empty first output row. Twelve point/sphere/body NVE/NVT/NPT/Langevin
continuations reproduce corrected snapshot velocities, diagnostics and
preserved particle spin exactly. They observe corrections of trajectory
snapshots, without claiming an integration schedule.
