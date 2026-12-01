# MatterWeave fluid free-energy manuscript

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
tectonic paper/fluid-structure-figure.tex
tectonic paper/fluid-overlap-figure.tex
tectonic paper/fluid-free-energy-figure.tex
tectonic paper/fluid-mechanism-figure.tex
tectonic paper/fluid-size-figure.tex
tectonic paper/fluid-length-figure.tex
tectonic paper/manuscript.tex
```

The figures have editable TikZ/PGFPlots sources in `paper/figures/`.
Tectonic runs bibliography and reference passes automatically. A conventional
TeX installation can use `pdflatex` for the figures and then
`pdflatex manuscript.tex`, `bibtex manuscript`, and two further `pdflatex`
passes from `paper/`. Packages include `geometry`, `amsmath`, `amssymb`,
`booktabs`, `graphicx`, `natbib`, `hyperref`, TikZ and PGFPlots.

The source archive includes generated data and PDFs, allowing compilation
without Git. After runtime changes, verify the recorded research commit in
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
