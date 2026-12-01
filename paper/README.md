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
- [Fluid study and reproduction guide](../docs/fluid-free-energy.md).

## Scientific question and result

Does a midpoint selected from a pilot overlap diagnostic improve endpoint
precision after accounting for added sampling work? The finite model has
32 particles, density 0.2 and temperature 1.5 in LJ units, with force-shifted
soft-core interactions. Eight independent replicas at each of two timesteps
compare seven windows with eight windows.

The pilot identifies the weak interval from activation 0.2 to 0.4. Adding
0.3 increases overlap through this interval and lowers observed
cost-normalized variance. At timestep 0.002 the refined excess Helmholtz
free energy per particle is -0.2930 +/- 0.0314, an approximate pointwise
95% Student interval. The variance-times-call-cost ratio is 0.308, with
paired bootstrap interval [0.138, 0.642]. Pair distributions and coordination
describe the accompanying local structural change.

The midpoint choice is exploratory. Shared configurations make the protocol
comparison paired. Eight replicas do not establish interval coverage,
equilibration or absolute free-energy accuracy. This study does not predict
a particular material's property, a bulk phase boundary or a chemical potential.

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
| 309 runtime module hashes and scientific input digests | `paper/research-evidence.json` |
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
tectonic paper/fluid-structure-figure.tex
tectonic paper/fluid-overlap-figure.tex
tectonic paper/fluid-free-energy-figure.tex
tectonic paper/manuscript.tex
```

The three figures have editable TikZ/PGFPlots sources in `paper/figures/`.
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
These metadata and successful remote CI are required before final release
publication; see `docs/releasing.md`.
