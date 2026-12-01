# NumPy soft-core Lennard-Jones

`NumpySoftCoreLennardJones` is an explicit float64 implementation of the
uniform Beutler 12-6 potential. It requires the arrays extra. Its physical
parameters and cutoff modes match `SoftCoreLennardJones`; existing models
and run files keep their reference evaluator.

```python
from matterweave import NumpySoftCoreLennardJones
from matterweave.array_md import periodic_md

pair = NumpySoftCoreLennardJones(
    epsilon=0.2, sigma=1.1, activation=0.7,
    cutoff=2.5, cutoff_mode="force_shift",
)
frames = periodic_md(
    [(0.0, 0.0, 0.0), (1.3, 0.2, 0.0)],
    [(0.0, 0.05, 0.0), (0.0, -0.05, 0.0)],
    (6.0, 6.0, 6.0), potentials=[pair], dt=0.002, steps=20, pressure=True,
)
records = list(frames)
assert records[-1].step == 20
energies = [f.potential_energy + f.kinetic_energy for f in records]
assert max(energies) - min(energies) < 1e-6
```

JSON run files use `"style": "softcore_lj_numpy"`; see the
[complete input](../examples/softcore_lj_numpy.json). Checkpoints embed this
style, including inside an `ActivationSchedule`, so continuation restores
the selected implementation. Exact continuation is tested within the same
Python/NumPy and numerical environment. The float64 force reductions need
not reproduce the reference trajectory byte for byte.

## Geometry, ranges and compositions

The vectorized path supports fully periodic orthogonal cells, uniform pair
parameters and float64 coordinates. Open or tilted cells, molecular weights
and extreme numerical ranges use the range-preserving reference evaluator.
The arrays dependency remains required for this explicit model choice.
Raw `radial` and `activation_derivative` observations retain reference
arithmetic. `max_atoms` and `max_pairs` bounds apply to both paths.

Ordinary fast-path scales cover sigma and cutoff from `1e-6` to `1e6`,
their ratio in the same interval, nonzero epsilon from `1e-12` to `1e12`,
activation zero or at least `1e-6`, exponent `1e-3` to 16, and softness zero
or from `1e-6` to `1e6`. Cell lengths use the first interval. Nonzero
separations outside `1e-6` to `1e6` sigma, or very large unwrapped coordinates,
also request the reference evaluator. A thin shell at the cutoff uses the
reference comparison to preserve the strict neighbor boundary. Fallback
preserves finite cell work when a radial force underflows.

This first accelerated model is a uniform term. Explicit typed radial
tables and periodic-image wrappers do not accept its class; use the
documented reference compositions for those cases. Coordinate and force
controls compose through the ordinary native interfaces. A fast kernel
does not establish compatibility with every control or backend.

## Validation

The [100-digit and continuation tests](../tests/test_softcore_numpy.py)
cover raw laws, every cutoff mode, Newton balance, coordinate and affine
energy differences, fallback cases and saved activation schedules. The
matched LAMMPS benchmark uses revision
`06428256f980b63d014d81b9ad973a6141976a1b` and the
[FEP potential definition](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/pair_fep_soft.rst)
and [source force law](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/FEP/pair_lj_cut_soft.cpp):

```sh
PYTHONPATH=. python3 -m benchmarks.softcore_numpy \
  --lmp build/reference-fep/lmp --out /tmp/mw-softcore-numpy
```

The numerical difference from reference accumulation is intentional.
Agreement with the analytic force law, pressure contractions and matched
trajectories is assessed with tolerances, while continuation within this
implementation is checked exactly.

The current record contains 32 matched source controls and 352 frames,
four standalone/scheduled continuation controls with and without Langevin
forces, and 2,398-test complete suites. The prior 80 reference continuations
retain all 511 compared blocks byte for byte. Runtime and wheel digests are
in `benchmarks/results/softcore-numpy/validation.json`.

[Calibrated throughput measurements](softcore-benchmarks.md) compare the
explicit models at three activations with seven interleaved trials and
larger NumPy-only cases. Those measurements use short repeated segments;
they do not establish production-trajectory speed or a LAMMPS speedup.
