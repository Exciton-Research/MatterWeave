# Cosine-flow kinetic and viscosity validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.cosine_flow \
  --lmp /path/to/lmp --out benchmarks/results/cosine-flow
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. The local reference includes MISC. See
[definitions and references](../../../docs/cosine-flow.md).

[results.json](results.json) retains 640 matched controls and 1728 source
frames, five separate audits, forty independent checks and twelve exact
native ensemble continuations. Largest source error divided by
max(1,abs(native)) is 5.552e-16 across profile amplitudes, biased kinetic
tensors/temperatures, explicit viscosity scaling, positions and velocities.
Inputs, particle data, full-precision dumps/screens and native records
remain available. The scalar is requested before source vector entries
so that the latter use a freshly calculated amplitude.

The matrix covers point/sphere/body/mixed particles, orthogonal/skew and
unwrapped geometry, whole/subset groups, two extra/constraint-removal
choices, raw/boosted/flowing velocities and profile-aware rescaling.
Source extra/dof is set to the explicit total removal count. Source bias
rescaling uses the current profile and both sides then recompute the
amplitude rather than assuming it is invariant on uneven sampled phases.
Sixty-four unforced LJ center trajectories add nine-frame comparisons;
finite-body rotation is outside those source trajectory comparisons.

Thirty-six random 100-digit trigonometric formulas match amplitudes,
tensors, energies and temperatures within 8.882e-15 absolute error. Four
uniform phases of a velocity profile of amplitude two plus unit y motion
give amplitude two, thermal energy two and temperature 4/9. Sampling only
the two cosine extrema instead gives measured amplitude four and retained
thermal energy four, verifying the fixed factor two rather than a discrete
least-squares fit. Independent 100-digit viscosity and dimensional-range
checks verify explicit units and avoid premature product loss.

Separate audits retain source mass normalization/prefactor overflow,
bare thermal-square overflow, raw angle multiplication overflow, empty
selection V=0/0 and early underflow in an equivalent viscosity variable.
Native amplitudes, biased moments and scaled viscosity remain finite.
The phase audit uses a (.1,.1,1e308) cell so reference processor-grid face
areas remain finite. bad-grid-* and explicit-bad-grid-* files retain
earlier (8,8,1e308) setup rejections before the compute was reached; those
setups are excluded from statistics. Nonfinite source JSON values are
strings. The final input explicitly specifies a one-process grid.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories reproduce the
complete analysis record after exact continuation, including bias values
and use of the current restored NPT cell. Analysis has no separate
accumulator. These short runs verify reproducibility and formulas, not a
statistically converged viscosity or a zero-drive extrapolation.
