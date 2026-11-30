# Selected minimization force-norm validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.minimization_norms \
  --lmp /path/to/lmp --out benchmarks/results/minimization-norms
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and references](../../../docs/minimization-norms.md).

[results.json](results.json) retains 1404 matched max/inf final minima
across cg and sd, all 43985 reported source states, twelve separate
arithmetic/equality audits, thirty-nine independent checks and one exact
native protocol continuation. Matrix controls cover zero/NULL coordinate
masks, group means, line/plane directions, orthogonal/skew/unwrapped
geometry, whole/subset/empty groups, three uniform spring stiffnesses and
unequal stiffnesses. Source input/reference data, full screens/final dumps
and native results/analytic targets remain available. Only final minima
count as matched frames; line searches and intermediate paths differ.

Every native control satisfies the selected 1e-10 force criterion. Largest
native analytic position error is 4.857e-10; largest source/native scaled
endpoint difference is 2.554e-8. Three hundred six source controls stop at
linesearch alpha zero above their selected tolerance, with largest source
analytic position error 5.736e-8. Each record retains selected source norm,
Euclidean source residual, stopping reason and a stiffness-based endpoint
comparison bound. Thirty-six initially zero-force controls report a
non-downhill source search; 1062 other source controls meet force tolerance.

Thirty-six random norms agree with independent 100-digit formulas within
floating rounding. Closed forces (3,4,0) and (1,2,2) give two=sqrt(34),
max=5 and inf=4. Twelve source audits cover squared-force overflow,
squared-force underflow and equality at ftol for max/inf under cg/sd.
Native unsquared criteria converge initially in these controls; source
arithmetic or strict inequality produces a different stopping result.
Raw nonfinite source norms remain in screens and are strings in JSON.

The checkpoint embeds an sd/max minimization stage followed by NVE and NVT.
Its source JSON is deleted before execution, and remaining positions,
velocities, forces and pressure reproduce exactly after restart. Unit
checks also prove that norm selection leaves cg/sd search directions
unchanged, report scaled body torque blocks and RATTLE/static tangent
norms, handle selected criteria that fit when the global length cannot,
retain initial budget semantics, cover nonlinear LJ and validate JSON.
Accelerated variants, RESPA, magnetic norms and box minimization were not
executed.
