# Reference kernels and practical system sizes

NumPy dynamics does not make every interaction a vectorized array kernel.
Ordinary LJ uses an optimized array path. Soft-core LJ, class-2, CHARMM,
Coulomb, screened real-space Coulomb, Morse and Gapsys models retain
standard-library reference arithmetic, including when composed inside array
dynamics, typed tables and image sums. Select system sizes using the actual
model and requested observations.

The supported-scope audit exposed excessive denominator growth in exact
rational pressure sums. The corrected evaluator caches cutoff values and
accumulates an enclosing binary interval for cell work. It accepts that sum
only when both endpoints round to the same double; otherwise it repeats with
the exact rational sum. This preserves the original correctly rounded result
without routinely growing one denominator across all interacting pairs.
Cartesian forces retain their exact rational sums, including the sign of
an underflowed zero. Neighbor searches compute each observed type-pair
cutoff once per search; pair ordering and arithmetic remain unchanged.

Radial forces that underflow as floats are recovered before dimensional
contractions. A force can round to zero while its product with a very large
separation gives finite virial and pressure. Uniform, typed and image paths
retain this work independently of rounded Cartesian force components.
Final outputs must still fit finite floats. Existing periodic-image bounds
and enumeration limits continue to apply.

## Measured costs

The [longer matched-limit measurements](reference-benchmarks.md) add five
12-step trials per model and separate initialization, force evaluation,
pressure and JSON output costs, with complete CPU and runtime provenance.
They measure the additional neighbor-cutoff optimization.

### Historical audit timings

The matched activation-one control uses Python 3.14.4, NumPy 2.5.5, one CPU,
one BLAS/OpenMP thread, three repetitions of three timed NVE steps, and
pressure enabled. Initialization is excluded. Both models use the same
configuration, coefficients, cutoffs and energy shifts.

| Family | Particles | Before steps/s | Corrected steps/s | Speedup |
| --- | --- | --- | --- | --- |
| LJ | 216 | 0.586 | 3.159 | 5.39x |
| CHARMM | 216 | 0.587 | 2.480 | 4.23x |
| LJ | 512 | 0.127 | 1.308 | 10.27x |
| CHARMM | 512 | 0.128 | 1.001 | 7.83x |

At 512 particles the ordinary paths measured about 2156 LJ and 453 CHARMM
steps/s. The remaining reference cost is substantial. These short measurements
support small validation and method-development systems; they do not establish
large-system production throughput or a speed comparison with LAMMPS.
Nonunit activation, image multiplicity and other force fields need separate
measurements. Maximum force differences in these matched limits are about
`1.3e-15`.

With the arrays extra installed, reproduce from the package root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.scope_audit --out /tmp/mw-performance --performance
```

The [original audit](../benchmarks/results/scope-audit/README.md) preserves
the failure evidence. The [fix verification](../benchmarks/results/audit-fixes/README.md)
records the completed implementation, raw performance measurements, numerical
range controls, source comparisons and packaging checks.
