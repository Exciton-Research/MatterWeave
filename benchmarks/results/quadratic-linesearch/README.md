# Quadratic line-search validation archive

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.quadratic_linesearch \
  --lmp /path/to/lmp --out benchmarks/results/quadratic-linesearch
```

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [definitions and source differences](../../../docs/quadratic-linesearch.md).

[results.json](results.json) retains 2106 matched final minima under cg/sd,
all three force norms and an explicit quadratic search in each engine.
The complete 66173 source-reported states remain available. Matrix controls
include frozen masks, group averages, line/plane subspaces, three cell
geometries, whole/subset/empty groups, three uniform spring stiffnesses
and unequal stiffnesses. Inputs, reference coordinates, screens, final
dumps, native results and analytic targets are retained. Intermediate
search paths differ; only final configurations count as matched frames.

Every native control meets its selected 1e-10 criterion. Largest native
analytic position error is 4.857e-10; largest source/native scaled endpoint
difference is 2.557e-8. Source has 1593 force-tolerance stops, 459 alpha-zero
stops above tolerance and 54 initially zero-force/non-downhill controls.
Largest source analytic error is 5.736e-8. Residual/stiffness comparison
bounds and source stopping reasons are retained in every record.

Forty-two independent checks include 100-digit restricted quadratic minima,
a nonlinear frozen-owner LJ minimum, reaction-energy and budget controls,
preserved state metadata and exact one-line spring roots under cg/sd.
Four separate audits retain two source absolute EPS_QUAD floor stops and
two nonfinite-force-square searches that terminate with lost atoms. Native
reaches the finite spring minimum in each audit. Failed source screens
remain intact; nonfinite numeric fields are strings in source JSON.

The deleted-source protocol embeds sd/inf/quadratic minimization followed
by NVE and NVT. Its remaining positions, velocities, forces and pressure
reproduce exactly after checkpoint restart. Unit checks add anisotropic
closed secant roots, huge energy offsets, finite roots despite intermediate
force differences outside floating range, invalid trials/evaluation limits,
body orientation, distance retraction and unchanged default backtracking.
Accelerated variants, RESPA and box minimization were not executed.
