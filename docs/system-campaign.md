# Bundled-system execution and continuation campaign

The 2026-12-08 campaign exercised **all 277 bundled JSON configurations**.
After repairing seven paths to external parameter tables, all 277 passed the
short execution and continuation checks. The configurations contain 1--64
particles and exercise 186 distinct top-level interaction classes. These are
software configurations, not 277 independently validated physical materials.

The complete [case table](../benchmarks/results/system-campaign-2026-12-08/cases.csv)
and [machine-readable report](../benchmarks/results/system-campaign-2026-12-08/results.json)
record every input, model class, backend, checkpoint result and original failure.
The report fingerprints runtime modules and inputs. Full stdout, stderr,
checkpoints and both exact campaign-driver versions are retained locally under
`build/system-campaign-2026-12-08/` and
`build/system-campaign-2026-12-08-path-fix/`.

## What was executed

Each configuration was run through the public CLI with its supplied model
parameters, timestep, geometry, initial state and seed settings. A NumPy run
advanced 20 steps with pressure reporting and saved a checkpoint. Two further
runs continued that checkpoint for four steps and ran the original input
uninterrupted for 24 steps. The publisher checked the completed step ranges.
Input minimization settings, when present, were retained.

| Check | Observed result |
| --- | --- |
| NumPy execution with finite reported numeric observations | 277/277 passed |
| Python reference execution and Python/NumPy observation comparison | 239/239 applicable inputs passed |
| Python execution not applicable to the selected input | 38 array-only ensemble, integrator or staged inputs |
| Restarted versus uninterrupted checkpoint arrays and metadata | 277/277 passed |
| Restarted versus uninterrupted scalar observations | 277/277 passed |
| Original checkpoint preserved by continuation | 277/277 passed |

Checkpoint comparisons cover 2,766 fields in total. Numeric array dtype,
shape and bytes must match; metadata are compared as decoded JSON values.
The test does not compare compressed NPZ container bytes. Scalar comparisons
use `abs(a-b) <= 1e-10 + 1e-8*max(abs(a),abs(b))` on the recorded CLI columns.
The largest absolute difference in applicable Python/NumPy observations was
`1.0000409788463172e-16`. CLI printing limits the precision of this scalar
comparison; it is not a full force-array comparison.

Examples include bonded chains, typed pair interactions, electrostatics,
variable charges, soft-core and scheduled models, molecular interactions,
covalent and many-body models, finite bodies, contacts, boundaries, imported
structures, minimization and ensemble controls. Detailed supported combinations
remain in the [backend matrix](support-matrix.md) and
[interaction catalog](native-coverage.md).

## Failures found and repaired

The first sweep completed with 270 passing configurations and seven failures.
Every failure was a missing upstream parameter file after workspace relocation.
The affected examples were `airebo-bc-images`, `airebo-images`,
`airebo-morse-images`, `meam-images`, `ms-meam-images`, `rebo-images` and
`spline-meam-images`. Their file paths were corrected to the workspace's
`lammps/potentials/` directory, then all seven were rerun successfully with
the same numeric settings. No model coefficients, integration tolerances or
comparison tolerances were changed.

The original failures remain in the published report. The final table combines
the 270 initial successes with the seven successful follow-ups. The summary
program verifies that the current inputs, imported files and runtime bytes
match their selected observations. The first sweep used six concurrent case
workers and the follow-up used four. Each subprocess used one BLAS/OpenMP
thread. Concurrent elapsed times are operational records, not throughput
benchmarks.

## Reproduce

Install the engine arrays extra. For the seven externally parameterized
examples, place the upstream LAMMPS source checkout at the workspace's
`lammps/` path. The checked parameter-file hashes are in the report. Other
installations must adjust those explicit file paths for their own checkout.
Use fresh output directories. From the engine root, run the full sweep.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=. \
python3 -m benchmarks.system_campaign \
  --out build/system-campaign-reproduction --workers 4
python3 -m benchmarks.system_campaign_summary \
  --initial build/system-campaign-reproduction/results.json \
  --out build/system-campaign-reproduction-summary
```

To reproduce the original combined report from the retained raw output,
use `--initial build/system-campaign-2026-12-08/results.json` and
`--followup build/system-campaign-2026-12-08-path-fix/results.json` when
calling the summary program. `--inputs` selects explicit examples for an
identified follow-up; the default includes every example JSON file.

## Interpretation for the software paper

This campaign demonstrates short executable workflows, backend observation
agreement and same-environment continuation for the supplied configurations.
It does not establish long-time stability, equilibration, material accuracy,
all parameter regimes, arbitrary model composition, MPI scaling, GPU execution
or cross-platform reproducibility. Several examples are small or single-cell
controls. The external LAMMPS tables supply parameters; this sweep does not run
independent LAMMPS trajectories for every configuration.

The [validation guide](validation.md) identifies separate analytic,
derivative, matched-source and package tests. The
[studied-system guide](studied-systems.md) identifies the existing longer
physical studies and their limitations. These forms of evidence remain
distinct when preparing the package paper.
