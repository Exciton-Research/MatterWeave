# Particle heat-field validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.particle_heat \
  --lmp /path/to/lmp --out benchmarks/results/particle-heat
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/particle-heat.md).

[results.json](results.json) retains 1264 matched controls and 6752 source
frames, six separate audits, forty independent checks and twelve exact
native ensemble continuations. Largest source error divided by
max(1,abs(native)) is 4.421e-16 across scale averages, per-particle rates,
positions and velocities. Full-precision source inputs, data, dumps,
screens and complete native events remain available.

The matrix covers point/sphere/body/mixed particles, orthogonal/skew and
unwrapped geometry, whole/subset groups, no/block/sphere/moving selections,
two/three dimensions, intervals one/three, signed/nonuniform owner fields,
spatial fields and time-dependent rates. Zero-field controls verify
inactive behavior. The 384 driven LJ trajectories contain thirteen frames
each and apply explicit evaluated fields after integration. Finite-body
rotation is outside the center-trajectory comparisons. Source planar
height is one and native height eight for its cutoff guard; pressures/
volumes are not compared. Dumps independently compare each rate field
rather than inferring it from final velocities.

Thirty-six random 100-digit formulas match velocity scales, corrected
velocities and measured heat within 5.441e-15 absolute error; largest
momentum residual is 1.488e-15. Closed unit masses at +1/-1 with fields
(3,0) give factors (2,1), velocities +1.5/-1.5 and measured heat 1.25,
despite requested sum three. A common +2 boost changes measured heat to
5.25. Uniform fields (.5,.5) equal one scalar .5 heat impulse, with measured
heat .5 rather than requested sum one. One zero scale from fields (-1,0)
gives velocities +.5/-.5 and measured heat -.75. These checks explicitly
verify the source rule's requested/measured distinction.

Separate audits retain source loss from laboratory/center energy
subtraction about a 2**30 velocity boost, scale-ratio overflow, total-mass
overflow, raw-square overflow, rate*interval overflow before dt and zero
field at zero motion yielding NaNs. Native local/factored calculations
retain finite updates and explicit measured energy. Nonfinite source
JSON values are strings. The source KOKKOS variant rejects atom-style
fields; these comparisons execute the base implementation.

Twelve point/sphere/body NVE/NVT/NPT/Langevin trajectories reproduce fields,
scales, corrected velocities and diagnostics after exact continuation.
Callers supply field configuration at events; trajectory checkpoints do
not install a field evaluator, heat scheduler or energy accumulator.
