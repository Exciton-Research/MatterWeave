# MatterWeave scientific working papers

The focused [molten-NaCl author-review manuscript](submission/manuscript.pdf)
centers on finite-window density underprediction after electrostatic
refinement. Its [SI](submission/supporting-information.pdf) preserves all
original diagnostics and the forty retrospective source-window combinations.
The [submission package](submission/README.md),
[cover letter](submission/cover-letter.md) and
[preparation guide](../docs/paper-submission.md) are complete for author
review. Author identities, declarations, reuse licenses and final journal
confirmation remain unprovided. It has not been submitted; an integrity
check must not be described as author approval or editorial acceptance.

The latest [material article](materials-followup.pdf) studies sampling
precision and electrostatic resolution in fluids, silicon, molten NaCl and
short-chain melts. It adds 80 fresh native trajectories, sixteen refined
salt thermal continuations and 32 long source controls with four seed groups per state.
The four targeted comparisons are 3 within the unchanged practical margins, 0 beyond and 1 inconclusive.
See the [source](materials-followup.tex),
[complete results](../docs/materials-followup-results.md),
[fixed methods](../docs/materials-followup.md),
[evidence](../benchmarks/results/materials-followup/README.md),
[four recorded movies](../docs/media/materials-followup/README.md) and
[PDF verification](materials-followup-verification.json).
This is an anonymous working manuscript; author and affiliation metadata
have not been supplied. It has not been submitted or accepted. Earlier
reports and original adverse/inconclusive observations remain unchanged.

Regenerate the latest article from the complete archived evidence:

```bash
python paper/generate_materials_followup.py
tectonic --keep-logs paper/materials-followup.tex
python paper/verify_materials_followup.py
```

The fresh-material campaign studies an argon-scaled fluid, SW silicon,
molten NaCl, refined thermal water and fresh longer polymer sampling:
[report PDF](materials-campaign.pdf), [source](materials-campaign.tex),
[physical observations and every practical comparison](../docs/materials-campaign-results.md),
[data selection](../benchmarks/results/materials-campaign/README.md),
[recorded movies](../docs/media/materials-campaign/README.md), and
[PDF verification](materials-campaign-verification.json).
Its 92 thermal trajectories use four independent seed groups within each
state; paired branches are not additional independent replicas. Matched
model references, experimental comparisons and numerical source checks have
separate interpretations. The report retains measured temperatures,
finite-window limitations and all inconclusive outcomes. This scientific
working report has author/affiliation placeholders and is not submitted or
accepted. Earlier reports and observations remain separate.

The completed additional-system study reports temperature response in
FCC aluminium, short-chain melts and rigid water with SPC/E parameters:
[report PDF](system-expansion.pdf), [source](system-expansion.tex),
[results and figures](../docs/system-expansion-results.md),
[data selection](../benchmarks/results/system-expansion/README.md), and
[PDF verification](system-expansion-verification.json).
It retains 48 independent primary trajectories and distinguishes the sixteen
longer polymer continuations from new independent parents. The original
chain-relaxation signal and water spatial-error floor remain in the evidence;
the separate follow-ups measure their sensitivity. The later higher-temperature
polymer window still differs, so the report makes no general chain-equilibration
claim. This exploratory study report supplements the fluid and copper articles
below; it is not a submitted or accepted paper.

The main article, `manuscript.pdf`, studies an intermediate-coupling sampling
bottleneck in a Lennard-Jones fluid. It connects local excluded-volume
structure to configurational overlap, replica uncertainty and the cost of
adding an alchemical window. This is a working scientific manuscript for
author review, not a submitted or accepted publication.

- Main article: [PDF](manuscript.pdf), [scientific source](research-main.tex).
- Supporting Information: [PDF](software-validation.pdf),
  [source](software-validation.tex). This preserves the software architecture,
  numerical audit, harmonic control and historical reference timings.
- [Bibliography](references.bib), [research evidence map](research-evidence.json),
  [document verification](verification.json).
- [Exploratory fluid study](../docs/fluid-free-energy.md) and
  [fixed follow-up and independent analysis](../docs/fluid-confirmation.md).
- [Adaptive overlap expansion](../docs/bridge-refinement.md) and
  [thermal diagnosis](../docs/thermal-followup.md), with generated figures and
  numbers recorded in `followup-evidence.json`.
- Material-specific article: [copper elasticity PDF](copper-elasticity.pdf),
  [source](copper-elasticity.tex), and [Supporting Information](copper-confirmation-si.pdf).
  The [per-PDF receipt](copper-elasticity-verification.json) identifies the
  completed evidence used by the actual build. Article templates and ongoing
  trajectories do not establish new results.
  The preserved [fresh common-window confirmation](../docs/copper-ensemble.md)
  contains the preceding shear experiment: 32 independent new 864-atom parents, both copper
  potentials, all four temperature/volume corners and 224 matched pairs over
  a common [64,160) ps window. That article centers on the physical path and stress
  observable, with derivative convergence and a temperature-matched primary
  experimental reference. Routine implementation checks and earlier campaigns
  are in the supplement. The derivative and shell figures retain every state
  and increment. All eight fresh states meet the six declared numerical checks;
  these checks do not establish exact canonical sampling or remove every
  curvature-versus-strain residual.
  The [diagnostic review follow-up](../docs/copper-sampling.md) corrects the
  original prose: the paired Mishin A curvature-minus-strain interval excludes
  zero, while D includes zero. Its generated decisions use full-precision
  intervals, and the original paper is retained in
  `history/copper-ensemble-2026-12-03/`. The original Mishin C window shift is
  now explicit in the main article. The completed exploratory, gauge-invariant
  regular-curvature split resolves a remaining radial/geometric Mishin
  contribution, while the fluctuation interaction remains unresolved. A
  separately registered 800-ps sampling study is complete: 16 exact native
  continuations and 136 source branches, with no new independent parents.
  Source A Langevin curvature-minus-strain intervals meet the practical margin
  at both amplitudes, while the native A curvature changes across windows.
  The native C window and C size/preparation comparisons remain inconclusive.
  All 222 pointwise diagnostic outcomes are retained.
  The [independent precision confirmation](../docs/copper-precision-results.md)
  is now complete: 64 new NPT parents, 576 fixed-endpoint source
  branches, balanced fresh preparation at two sizes, and the complete
  microscopic four-corner interaction. Its results remain separate from
  the earlier conditional cohort. The main article and supplement now use
  these verified outcomes: the new size and native warm-window comparisons
  meet the original practical margin; the full microscopic interaction is
  resolved as nonzero for Mishin and practically small for universal-3.
  Earlier inconclusive intervals remain unchanged in their historical studies.
  The separately registered
  [native/source warm companion](../docs/copper-native-precision.md) adds
  sixteen paired 1600-ps trajectories per engine, sharing sixteen of those
  new warm parents. It does not increase the combined independent-parent
  count or establish a native full four-corner interaction.
  The [reporting guide](../docs/copper-precision-reporting.md) identifies
  current status and the outcome-bound paper, figure and movie generators.
  [Per-case independent audits](../docs/copper-precision-evidence.md#checking-completed-cases-during-collection)
  check completed raw trajectories during collection, without reporting a
  partial interaction or replacing complete-cohort statistical verification.
  The exact pre-precision article and supplement remain in
  `history/copper-sampling-2026-12-03/`; later results do not revise their
  original intervals.
  The [earlier study guide](../docs/copper-confirmation.md) describes the temperature--volume
  experiment, its frozen protocol, 396 matched trajectory pairs, four coordinate
  movies, and all controls. Eight independent parents per condition supply
  approximate pointwise intervals; correlated branches are not extra replicas.
- The [reverse-path and convergence follow-up](../docs/copper-path.md) adds
  544 matched native/source records: paired window/timestep/bath controls,
  both temperature-volume routes, direct unstrained pressure, a larger
  1372-atom universal-3 cell and a second, Mishin EAM1 copper potential.
  That earlier expanded material article used both copper archives, whose
  controls remain in the current supplement. Longer replays do not add independent parents.
  The native Mishin shear volume fractions are 0.639 [0.635,0.643] on the
  original route and 0.569 [0.566,0.572] on the reverse route. The native
  interaction is -0.470 [-0.509,-0.432] GPa; LAMMPS also resolves a negative
  interaction. The
  corresponding universal-3 shear interaction intervals include zero at
  both 864 and 1372 atoms. These fractions describe loaded Cauchy-stress
  responses. Source window sensitivity remains in the retained article snapshots and SI.
- The original eight-parent article and Supporting Information remain
  byte-identical in `historical-copper-confirmation.{tex,pdf}` and
  `historical-copper-confirmation-si.{tex,pdf}`, with their original verification.
- The [stress-convention analysis](../docs/copper-response.md) adds the exact
  same-state second Piola transformation and joint uncertainty. Universal-3
  shear volume shares rise from about 57% to 84%; Mishin retains unequal
  path assignments at approximately 94% and 87%. These are secondary loaded
  stress responses, with the original Cauchy estimates preserved. The
  preceding article and supplement have an additional exact snapshot in
  `history/copper-path-2026-12-02/`, including their original PDF receipts.
- The same guide reports 120 matched 160-ps controls and an independent
  configurational shear estimate. All 80 matching strain prefixes and
  72 source-curvature configurations pass; the unstrained Mishin streams
  are not mistaken for earlier prestress replays. A separate post hoc
  84-energy diagnosis identifies strong universal-3 cutoff-crossing
  sensitivity in energy curvature. Those earlier component values are conditional
  on their declared increment and did not establish a converged microscopic
  allocation, even when their total agreed with strain measurements.
- `copper-ensemble-evidence.json` records the fresh figures, tables and numerical
  statements. `reference-data/chang-himmel-1966-c44.json` identifies the primary
  author report and the two smoothed 300/600-K shear values, with its reported
  uncertainty kept separate from model parent intervals. The separate
  `benchmarks/results/copper-cancellation-control/` reexamines all four earlier
  selected configurations: it distinguishes tiny-increment energy cancellation
  from cutoff crossings without adding fresh parents or changing the registered
  increment set. The immediately preceding article and supplement remain exact
  snapshots in `history/copper-response-2026-12-02/`.
- The [static copper study](../docs/copper-elasticity.md) supplies the separately
  archived zero-temperature reference. The earlier
  [four-parent finite-temperature study](../docs/copper-temperature.md) and
  `historical-copper-elasticity.{tex,pdf}` retain their original observations,
  figures and interpretation. They use different momentum and sampling settings.

![Pre-precision common-window copper shear responses and path assignments](copper-ensemble-paths.png)

The [visual gallery](../docs/gallery.md) includes four recorded copper videos,
two animated previews and the mechanism, experimental-reference and fluid
sampling figures. Each visual retains its study and physical-time labels.

## Additional completed studies

The original 192-trajectory frozen confirmation remains intact. A separate
eleven-state experiment uses four fresh N=256 replicas. Its adaptive
fifteen-state expansion adds 16 new window trajectories and replays 44 common
trajectories solely to evaluate additional cross-state energies. All 217,800
retained values match exactly. Replays are not additional independent replicas.
All four full fifteen-state independent comparisons pass; the seven-state
subset retains four default-initialization failures. Minimum full-grid
adjacent overlaps exceed the prespecified 0.01 diagnostic target. The endpoint
mean is -0.3064 per particle, with a descriptive four-replica interval
[-0.3171,-0.2957]. This adaptive result does not establish a globally optimal
grid or calibrated interval coverage.

The Supporting Information adds 48 extended thermal controls and continuation
of the original three cold-start runs. Their continued mean is 1.5924, with
an interval including the target 1.6. The separately archived static FCC copper
study reports equilibrium structure, cubic stiffness, directional Young moduli,
94 matched source calculations and experimental temperature context.
Elastic constants were fitting targets for the potential family, so the
comparison is not held-out validation of a new force field.

Complete compressed scalar observations, multistate energies, selected
recorded-coordinate videos and desktop study summaries are under
`benchmarks/results/research-followup/`. The desktop reads compressed records
directly. Static copper coordinate series are labeled as configuration indices,
not elapsed molecular-dynamics time.

The historical copper companion includes the earlier finite-temperature matrix: 124 native and 124 source trajectories, matched-temperature expansion, paired isothermal stiffness, all source controls and isolated 2,000-step trajectory trials. Full compressed observations and two recorded NPT movies are under `benchmarks/results/copper-temperature/`. Each pointwise uncertainty estimate uses four independent roots per size/temperature; branch and frame counts are not replica counts.

In that earlier cohort, the 256-atom native C44 decreases from 69.15 to 61.85 GPa between 300
and 600 K; the independent-group difference interval is [-7.66,-6.94] GPa.
Finite-size and window sensitivity remain visible. Matching the expansion
reference does not establish canonical sampling: appreciable center-of-mass
kinetic fractions limit interpretation of the NPT volumes. The article
reports these fractions for every root and retains all observations.

## Scientific question and results

How do local structure, full-configuration overlap and the precision of an
alchemical free energy change with particle count? The specified finite
model uses density 0.2, temperature 1.5 and force-shifted soft-core LJ.
The pilot identifies a weak interval from activation 0.2 to 0.4 and motivates
an added 0.3 state.

A protocol committed before follow-up collection fixes both schedules,
fresh seeds and the analysis definitions. Eight replicas at each of
32, 108 and 256 particles give 192 trajectories and 61,440 observations.
Equilibration and production are each twice the pilot duration.

| N | Primary variance-times-cost ratio [bootstrap interval] | Including structural correlation |
| --- | --- | --- |
| 32 | 0.654 [0.292, 5.069] | 0.912 [0.185, 4.052] |
| 108 | 0.064 [0.015, 0.191] | 0.215 [0.103, 0.350] |
| 256 | 0.243 [0.030, 0.765] | 0.769 [0.271, 3.525] |

The fresh small-system sample does not establish the original pilot's
precision gain at this uncertainty. The 108-particle comparison supports
observed variance reduction under both thinning rules. At 256 particles,
the conclusion depends on thinning, and the coarse path is nearly
disconnected. These are per-schedule call-cost comparisons, not wall times
or measures of absolute free-energy accuracy.

Coordination at activation 0.2 changes from 0.673 to 0.686 between 32 and
256 particles, while the standard deviation of the full forward 0.2-to-0.4
reweighting energy grows from 11.7 to 34.1. Local contact structure therefore
does not certify whole-configuration overlap.

Independent PyMBAR checks retain eight default coarse-protocol mismatches
at N=256. All refined comparisons and the smaller-system comparisons pass
the unchanged tolerances. Alternate initialization, solver warnings and
logarithmic count-flow checks are archived. Reference initialization is a
consistency diagnostic, not independent confirmation.

The study tests one state point and fixed schedules. It does not establish
a global optimum, calibrated interval coverage, equilibration of every slow
mode, a bulk free energy or a prediction for a particular material.

## Evidence and provenance

Paths below are relative to the repository root.

| Evidence | Record |
| --- | --- |
| Pilot: 112 trajectories, 17,920 observations | `benchmarks/results/fluid-pilot/` |
| Refined: 128 trajectories, 20,480 observations | `benchmarks/results/fluid-free-energy/` |
| Cross-state energies and kinetic/pressure observations | `samples.csv` in those directories |
| Finite-N shell distributions: 6,400 rows | Refined `structure.csv` |
| All 179,200 retained pilot values identical | Refined `environment.json`, `matched_pilot` |
| Paired MBAR, BAR, prefix, overlap and uncertainty analyses | Refined `results.json` |
| Fixed follow-up: 192 trajectories at three sizes | `benchmarks/results/fluid-confirmation-{32,108,256}/` |
| Frozen plan and follow-up evidence | `paper/confirmation-protocol.json`, `paper/confirmation-evidence.json` |
| Independent pilot analysis and conditioning controls | `benchmarks/results/fluid-independent/`, `benchmarks/results/fluid-conditioning/` |
| 309 runtime module hashes and pilot input digests | `paper/research-evidence.json` |
| Kernel source controls and installed validation | `benchmarks/results/softcore-numpy/validation.json` |
| Momentum-controlled copper: 396 native and 396 source runs | `benchmarks/results/copper-confirmation/` |
| Copper protocol, generated figures and coordinate checks | `paper/copper-confirmation-protocol.json`, `paper/copper-confirmation-evidence.json` |
| New 310-module EAM runtime and installed-package checks | `benchmarks/results/copper-eam-validation/` |
| Copper reverse paths, pressure and conditional convergence: 544 pairs | `benchmarks/results/copper-path/` |
| Follow-up protocol, figures and complete-cohort covariance | `paper/copper-path-protocol.json`, `paper/copper-path-evidence.json` |
| Previous complete source/installed/standard-library matrices: 2414 tests | `benchmarks/results/copper-path-validation/` |
| Targeted 160-ps controls and independent curvature estimator: 120 pairs | `benchmarks/results/copper-response/` |
| Same-state stress conversion, response figures and derived numbers | `paper/copper-response-evidence.json` |
| Fresh draft-distribution and scientific-helper checks | `benchmarks/results/copper-response-package/` |
| Post hoc cutoff diagnosis: four configurations, 84 source energies | `benchmarks/results/copper-curvature-diagnostic/` |
| Fresh common-window confirmation: 32 new parents and 224 matched pairs | `benchmarks/results/copper-ensemble/` |
| Energy, virial, cutoff-shell and component figures and numeric statements | `paper/copper-ensemble-evidence.json` |
| Earlier-state cancellation control and primary experimental transcription | `benchmarks/results/copper-cancellation-control/`, `paper/reference-data/chang-himmel-1966-c44.json` |
| Separate fresh-cohort scientific-tool tests: 18 cases | `benchmarks/results/copper-ensemble-validation/` |
| Exploratory gauge-invariant split: 3072 original primary configurations | `benchmarks/results/copper-mechanism/` |
| Conditional 800-ps follow-up: 16 native and 136 source trajectories | `benchmarks/results/copper-sampling/` |
| Full source-table/checkpoint audit and nine separate research-tool tests | `benchmarks/results/copper-sampling-validation/` |
| Four recorded videos and two verified GIF previews for the guides | `docs/media/manifest.json`, `docs/media/verification.json` |
| Original frozen software audit | `paper/evidence.json`, `benchmarks/results/audit-fixes/` |
| Historical harmonic and timing evidence | `paper/workflow-evidence.json`, `paper/throughput-evidence.json` |

The generator checks raw-data digests and every runtime module. It derives
numerical prose, tables and figure CSVs without rerunning simulations.
Historical generators use their separately recorded commits; their older
audit results are not measurements of the new kernel.

## Rebuild

From the repository root, using Python 3.10 or newer:

```sh
python3 paper/generate_research.py
python3 paper/generate_confirmation.py
python3 paper/generate_followup.py
python3 paper/generate_copper_temperature.py
python3 paper/generate_copper_confirmation.py
python3 paper/generate_copper_path.py
tectonic paper/fluid-structure-figure.tex
tectonic paper/fluid-overlap-figure.tex
tectonic paper/fluid-free-energy-figure.tex
tectonic paper/fluid-mechanism-figure.tex
tectonic paper/fluid-size-figure.tex
tectonic paper/fluid-length-figure.tex
tectonic --keep-logs paper/manuscript.tex
tectonic --keep-logs paper/software-validation.tex
tectonic --keep-logs paper/copper-elasticity.tex
tectonic --keep-logs paper/copper-confirmation-si.tex
python3 paper/verify_documents.py --regenerate
```

The follow-up generator uses NumPy and Matplotlib; install
`benchmarks/requirements-science.txt` for the research environment. The data
publisher's optional video step additionally uses the separate desktop's
media extra. Simulations and package imports install no dependencies at runtime.

The original fluid figures have editable TikZ/PGFPlots sources in `paper/figures/`.
The thermal and bridge figures use `paper/generate_followup.py`; the
momentum-controlled copper figures use `paper/generate_copper_confirmation.py`
and the reverse-path, prestress and convergence figures use
`paper/generate_copper_path.py`. These generators require their complete
verified observation archives.
The fresh copper figures and tables use `paper/generate_copper_ensemble.py`,
with all 224 matched pairs, 5184 saved configuration sweeps and 960 source
evaluations verified before generation. `--ensemble-tools-log` attaches the
separate fresh scientific-tool test execution to document verification.
The reviewed interval decisions use `paper/generate_copper_review.py`;
the gauge-invariant split uses `paper/generate_copper_mechanism.py` and
`benchmarks/results/copper-mechanism/`. Complete archive reanalysis is recorded
before figure generation. `--sampling-tools-log` attaches the separate nine
scientific regression and analytic controls; these do not enlarge the frozen
core runtime test count.
Byte-identical figure regeneration requires matching NumPy/Matplotlib
versions and font settings. Figure-evidence receipts record the producing
package versions and generator code; the latter fixes the font family.
Another compatible environment can give different rendering bytes; keep
its new outputs and receipt separate instead of changing published records.

The document verifier needs the optional PyMuPDF package. It checks embedded
fonts, final TeX/BibTeX diagnostics, all follow-up input and output hashes, and
byte-identical figure/table regeneration. It writes separate verification
records for the four current PDFs, including the copper Supporting Information. Pre-extension records remain in
`historical-verification.json` and
`historical-software-validation-verification.json`; their test counts and
document sizes describe their original revisions. Optional `--docs-report`,
`--tools-log`, `--development-tools-log`, `--gui-log` and `--desktop-log` arguments attach completed local
checks to the current records.

Tectonic runs bibliography and reference passes automatically. A conventional
TeX installation can use `pdflatex` for the figures and then
`pdflatex manuscript.tex`, `bibtex manuscript`, and two further `pdflatex`
passes from `paper/`. Packages include `geometry`, `amsmath`, `amssymb`,
`booktabs`, `graphicx`, `natbib`, `hyperref`, TikZ and PGFPlots.

The source archive includes generated tables and PDFs, allowing compilation
without Git. Full copper observations and movies are checkout resources; the
installed engine wheel does not bundle this complete archive. After runtime changes, verify the recorded research commit in
a Git checkout with `python3 paper/generate_research.py --historical-snapshot`.
Historical software tables require their recorded commits:

```sh
python3 paper/generate_results.py --historical-snapshot
python3 paper/generate_workflow.py --historical-snapshot
python3 paper/generate_throughput.py --historical-snapshot
tectonic paper/software-validation.tex
```

The current kernel's calibrated benchmark summary is generated with
`python3 paper/generate_numpy_throughput.py` from
`benchmarks/results/softcore-numpy-throughput/results.json`. Its table is
included in the Supporting Information; the main article uses a separate
evaluator-call cost proxy for its sampling comparison.

Original matched LAMMPS controls and exact pre-audit continuations also need
the executable and baseline installation specified in
`benchmarks/results/audit-fixes/README.md`. They are not runtime dependencies.

## Author review and publication metadata

Authors must supply names, affiliations, corresponding-author details,
contributions, funding, acknowledgements and competing-interest declarations.
No identities or declarations are inferred from account or repository names.
A target journal has not been selected; the article uses a neutral format.

The license, release identifier and archival accession remain unconfirmed.
The development repository URL does not establish a public release or DOI.
These metadata and completed local validation are required before final
release publication; see `docs/releasing.md`.
