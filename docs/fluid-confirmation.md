# Independent confirmation of fluid sampling

The follow-up study fixes the two alchemical schedules before collecting
fresh trajectories. The plan is in `benchmarks/protocols/confirmation-protocol.json` and
will be identified by its Git commit and SHA256 in each calculation record.
This is a dated repository protocol, not an external preregistration.

The question is whether the pilot's midpoint benefit reproduces with fresh
seeds and persists as particle count increases. The fixed model retains
rho=0.2, T=1.5 and force-shifted Beutler LJ. The eight-state schedule includes
activation 0.3; the paired seven-state control removes that ensemble while
retaining identical selected configurations in common windows.

## Frozen design

- Particle counts: 32, 108, 256, using cubic FCC initial configurations.
- Eight independent replicas per particle count, timestep 0.002.
- Eight equilibration time units and 32 production units, observed every 0.1.
  Both durations are twice the pilot's corresponding duration.
- The documented fresh seed ranges do not overlap the pilot's streams.
- Primary thinning and estimators follow the pilot. A secondary analysis
  also includes the structural correlation diagnostic in the thinning stride.
- Fixed-stride production prefixes of 8, 16 and 32 units assess length
  sensitivity. These nested estimates are correlated.
- PyMBAR 4.0.3 checks the same reduced energies, selected configurations,
  counts, free-energy profiles, overlap matrices and adjacent BAR increments.

All replicas are retained. A failed or weakly connected estimate is a result
to report, not a reason to choose a different seed or add a favorable window.
Variance ratios require all eight paired estimates to be finite. The fixed
schedule may become inadequate as system size increases; the protocol does
not assume the midpoint benefit generalizes.

## Collection

From a Git checkout with the arrays extra installed:

```sh
for particles in 32 108 256; do
  for replica in 0 1 2 3 4 5 6 7; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
      python3 -m benchmarks.fluid_confirmation --particles "$particles" \
      --replica "$replica" --out "build/confirmation-$particles"
  done
  python3 -m benchmarks.fluid_confirmation_analysis --particles "$particles" \
    --data "build/confirmation-$particles" --merge --workers 8
done
```

Each completed replica has a receipt and raw files under `replicas/`.
Repeating a command reuses only completed replicas whose collection identity
and data hashes match. An interrupted replica is restarted in full. Optional
`--cpu` binds one collector to an allowed Linux CPU. Collectors for different particle counts use separate output directories;
workers for distinct replicas of one size share a parent directory and
write separate replica folders. Timings are not scientific outcomes.

The reference-analysis command merges observations into `samples.csv` and
`structure.csv`, records endpoint controls and runtime digests, and analyzes
the paired schedules. The collection driver also offers `--analyze-only`
for the original unconditioned reference analysis. The conditioned command
above is used for the published follow-up.

## Interpretation

Free energies remain finite-system excess Helmholtz energies per particle,
not chemical potentials or bulk extrapolations. The per-schedule work proxy
includes equilibration and cross-state energy calls, excluding pilot design,
validation, structural diagnostics and analysis. Approximate Student and
paired bootstrap intervals do not establish calibrated coverage.

Agreement between estimator implementations checks numerical analysis.
Fresh sampling, length sensitivity and particle-count dependence answer
separate scientific questions. Neither estimator agreement nor a small
solver residual proves equilibration or absolute interacting accuracy.

Collection and findings are recorded separately from the original
exploratory evidence; see `docs/fluid-free-energy.md` for that pilot study.

Independent analysis uses optional research dependencies:

```sh
python3 -m pip install -r benchmarks/requirements-science.txt
python3 -m benchmarks.fluid_independent --data build/confirmation-32 \
  --out build/confirmation-32-independent.json
```

Repeat for other sizes. Each report records actual NumPy, SciPy and PyMBAR
versions and PyMBAR source hashes. The checker uses the recorded strides;
it does not estimate a second set of selected configurations. Student
intervals are independently formed with SciPy from PyMBAR replica endpoints.
This verifies interval arithmetic, not the coverage of the intervals.

For parallel collection, distinct `--replica` indices can share one output
directory. Each worker writes only its own replica folder. Once all eight
are complete, use `--merge-only` to verify and merge them before analysis:

```sh
python3 -m benchmarks.fluid_confirmation --particles 32 --replica 0 \
  --out build/confirmation-32
python3 -m benchmarks.fluid_confirmation --particles 32 --merge-only \
  --out build/confirmation-32
```

The first command collects just replica zero; replicas one through seven
must also finish before merging. Recovery checks the numerical environment
and physical inputs while retaining the original worker's CPU affinity in
its metadata. It permits a different allowed CPU for a recovered job.

## Numerical conditioning

For the published follow-up analysis, use the parallel reference-analysis
command after all replicas are collected:

```sh
python3 -m benchmarks.fluid_confirmation_analysis --data build/confirmation-32 \
  --particles 32 --merge --workers 8
python3 -m benchmarks.fluid_sensitivity --data build/confirmation-32 \
  --out build/confirmation-32-sensitivity.json --workers 8
```

These commands use state-constant invariance to initialize the same MBAR
equations close to their root. Adjacent BAR supplies constants a_i; the
reference solver receives u'_i = u_i - a_i and the result restores each
a_i - a_reference. This computational conditioning was introduced after
collection began. It changes no trajectory, selected frame, count,
estimator, solver tolerance or statistical definition in the frozen plan.

Analytic constant ensembles, including an unsampled target, check offset
restoration. The original pilot roots supply a second numerical control.
Independent PyMBAR always uses the original unshifted energies. This
comparison also checks any floating-point rounding introduced by subtracting
the constants. Conditioning code hashes and solver diagnostics are saved.
The sampling protocol file itself remains unchanged.

## Preserve independent-analysis failures

The independent checker writes its report before returning a nonzero exit
status when a fixed comparison tolerance is exceeded. For a scientific
collection that must retain negative outcomes, `--record-mismatches` keeps
the pipeline running while the report's `passed` value remains false:

```sh
python3 -m benchmarks.fluid_independent --data build/confirmation-256 \
  --out build/confirmation-256-independent.json --record-mismatches
```

This flag does not change tolerances or make a failed check pass. The report
retains default, BAR-initialized and reference-initialized comparisons, solver
warnings, and logarithmic count-flow diagnostics across ordered state cuts.
Reference initialization is a consistency diagnostic, not independent
confirmation. In the completed N=256 experiment, all eight coarse default
comparisons fail the fixed tolerance, while all refined comparisons pass.
The 32- and 108-particle default comparisons pass.

## Completed results

The records in `benchmarks/results/fluid-confirmation-32/`,
`fluid-confirmation-108/` and `fluid-confirmation-256/` retain every fresh
replica. Each directory contains raw energies and structure, primary
results, independent checks in `validation.json` and prespecified sampling
sensitivities in `summary.json`.

| N | Seven-state F_ex/N | Eight-state F_ex/N | Primary cost ratio [bootstrap interval] |
| --- | --- | --- | --- |
| 32 | -0.3069 +/- 0.0419 | -0.3060 +/- 0.0315 | 0.654 [0.292, 5.069] |
| 108 | -0.2172 +/- 0.0409 | -0.3067 +/- 0.0096 | 0.064 [0.015, 0.191] |
| 256 | -0.1221 +/- 0.0273 | -0.2764 +/- 0.0125 | 0.243 [0.030, 0.765] |

Energy intervals are approximate pointwise 95% Student half-widths. Ratios
use the same per-schedule work proxy as the pilot. The 32-particle interval
does not independently establish the original gain. Including structure in
thinning gives ratios 0.912 [0.185, 4.052], 0.215 [0.103, 0.350] and
0.769 [0.271, 3.525], respectively. The largest-system precision conclusion
therefore depends on the thinning analysis.

The minimum adjacent entry of the mean coarse overlap matrix decreases
from 0.043 at N=32 to about 1.2e-21 at N=256; individual large-system links
reach about 1e-28. The refined large-system minimum is about 0.0012.
At activation 0.2, coordination changes from 0.673 to 0.686 between the
smallest and largest systems, while the forward 0.2-to-0.4 work standard
deviation rises from 11.7 to 34.1. Similar local contacts do not establish
global reweighting overlap.

All eight large-system coarse default PyMBAR comparisons fail the original
2e-8-per-particle profile tolerance. Their initialization diagnostics and
solver warnings remain in the report; smaller sizes and all refined cases
pass. A separate logarithmic cut-flow check finds reference imbalances
below 7.5e-11 across all follow-up cases, compared with a default independent
imbalance reaching 74.4. These findings diagnose numerical sensitivity in a
weakly connected data set; they do not make a physical accuracy claim.

The changing refined means across particle counts cannot be assigned solely
to finite-system thermodynamics while sampling and protocol sensitivity
remain unresolved. No bulk extrapolation or material-specific prediction
is made. Rebuild the scientific tables and figures with
`python3 ../../papers/generate_confirmation.py`; [confirmation evidence](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/confirmation-evidence.json)
records every input digest and the resulting summaries.

All three follow-up ideal-pressure intervals contain the analytic value
0.3. Maximum discrepancies in the ordinary force-shifted LJ endpoint
controls are below 7e-13 in the specified units. Each control uses the
first recorded configuration of a fully coupled trajectory. These checks
assess endpoint implementation and an ideal limit, not absolute interacting
free-energy accuracy. Only the original pilot compares two timesteps;
the single-step follow-up does not separately bound its integration bias.
