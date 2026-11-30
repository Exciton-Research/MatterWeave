# Static force-subspace minimization validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.projected_minimization \
  --lmp /path/to/lmp --out benchmarks/results/projected-minimization
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and references](../../../docs/projected-minimization.md).

[results.json](results.json) retains 351 matched final minima, all 10980
reported source minimization states, and forty independent checks. Only
final states count as matched frames: the native/source line searches
and intermediate iteration paths differ. The matrix covers constant
zero/NULL force masks, zero-offset group means, line/plane directions,
orthogonal/skew/unwrapped geometry, whole/subset/empty groups, three
uniform stiffnesses and unequal spring stiffnesses. Source input, initial
reference data, complete minimization screens and final dumps plus native
positions, energy, forces, convergence and analytic targets remain per case.

Every native control meets the requested restricted-force tolerance 1e-10.
Largest native position error against the independent 100-digit restricted
quadratic target is 3.886e-10. Largest source/native scaled final difference
is 2.554e-8. Seventy-eight source runs stop with linesearch alpha zero above
the requested tolerance; their largest source position error against the
analytic target is 5.736e-8. Records retain actual source force norm and
stopping reason. Endpoint comparisons use the reported source residual
and the smallest spring stiffness to bound its remaining displacement,
with a 2e-8 comparison floor. Native force/analytic requirements are not
relaxed for those cases. Nine fully frozen initial states have zero force
and source reports a non-downhill search; 264 other source controls stop
at their requested force tolerance.

Thirty-six independent random 100-digit constrained quadratic targets
include unequal per-owner stiffnesses and all four projection families.
Largest independent native position error is 3.993e-10. A frozen-owner LJ
pair reaches the closed distance 2^(1/6) while keeping the frozen owner
unchanged. Fully frozen springs retain nonzero reaction energy at zero
restricted force. Evaluation-budget and nonposition-State preservation
checks are included.

The before-coordinate-roundoff files in the unwrapped all-owner plane
case retain the initial native failure: 2000 iterations left force norm
1.307e-7. Coordinate rounding changed frozen reaction energy and admitted
steps with a larger allowed gradient. The finished implementation anchors
trial displacements to the initial subspace and bounds energy uncertainty
from reaction work and coordinate spacing. The same case reaches force
norm 6.208e-11 in 22 iterations/67 energy evaluations. A regression checks
strict tolerance and an iteration budget, without widening force tolerance.

Unit tests additionally cover frozen coordinates exactly across particle
shapes, independent body metadata, unequal-stiffness group translation,
mass independence, nonlinear LJ relaxation, JSON acceptance, unsupported
ordering/regions/drives/distance constraints, and numeric range rejection.
The force-replacement archive was rerun with its zero-force minimization
scope control now supported; its earlier rejection record remains archived.
Accelerated variants, RESPA, box minimization and damped minimizers were
not executed. This archive does not claim arbitrary force modifiers define
a conservative restricted minimization problem.
