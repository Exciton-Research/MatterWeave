# Independent confirmation of fluid sampling

The follow-up study fixes the two alchemical schedules before collecting
fresh trajectories. The plan is in `paper/confirmation-protocol.json` and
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
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.fluid_confirmation --particles 32 --out build/confirmation-32
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.fluid_confirmation --particles 108 --out build/confirmation-108
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.fluid_confirmation --particles 256 --out build/confirmation-256
```

Each completed replica has a receipt and raw files under `replicas/`.
Repeating a command reuses only completed replicas whose collection identity
and data hashes match. An interrupted replica is restarted in full. Optional
`--cpu` binds one collector to an allowed Linux CPU. Parallel collectors use
separate output directories; timings are not scientific outcomes.

The program merges replica observations into `samples.csv` and `structure.csv`,
records endpoint controls and runtime digests, and analyzes the paired schedules.
`--analyze-only` reuses a complete merged observation directory.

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
