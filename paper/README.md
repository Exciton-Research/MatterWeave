# MatterWeave research manuscript

This directory contains a complete working manuscript in a general software
and numerical-methods format. It describes MatterWeave and the frozen
2026-11-30 validation snapshot. It is a draft for author review, not a
submitted or accepted publication.

- [Read the compiled paper](manuscript.pdf).
- [Edit the LaTeX source](manuscript.tex).
- [Inspect the bibliography](references.bib).
- [Inspect the machine-readable evidence map](evidence.json).
- [Inspect document and example checks](verification.json).
- [Read the user guide](../docs/user-guide.md).

## Scientific scope

The paper covers model composition, execution paths, physical-phase
checkpoints, range-preserving force/virial contractions, bounded rational
cell-work accumulation and conditioning-aware MBAR convergence. A separate
sampled harmonic workflow adds timestep and sample-count sensitivity with
uncertainty across independent replicas. Reported results include archived
small-system comparisons and diagnostic timings.
It does not claim new force-field theory, a new statistical estimator,
complete LAMMPS parity or optimized throughput for all native models.

## Evidence map

All paths below are relative to the repository root.

| Claim | Saved evidence |
| --- | --- |
| Five complete passing test runs | `benchmarks/results/audit-fixes/report.json`, `logs/` in the same directory |
| 80 matched LAMMPS controls / 400 frames | `benchmarks/results/audit-fixes/source-multistate/results.json` and neighboring case directories |
| 48 independent finite-state MBAR checks | `independent` records in that source comparison JSON |
| Wrong MBAR fixed-point answer and corrected roots | `benchmarks/results/scope-audit/audit.json`, `benchmarks/results/audit-fixes/audit.json` |
| Nonzero cell work despite force underflow | The `virial` records in those audit files; `tests/test_softcore_cell_work.py` |
| 80 byte-identical continuations / 511 blocks | `benchmarks/results/audit-fixes/bitwise-continuation.json`, `continuation/` arrays and verification records |
| Eleven historical checkpoint cases | `benchmarks/results/audit-fixes/logs/checkpoint-compatibility.log` |
| Before and corrected reference timings | `benchmarks/results/scope-audit/performance.json`, `benchmarks/results/audit-fixes/performance.json` |
| Exact audited runtime | Module digests in `paper/evidence.json`; distribution digests in the audit-fix report |

The data generator verifies every current runtime module against the frozen
audit digests. It then derives macros, tables, plot CSVs and the evidence map
from the saved JSON. A runtime mismatch stops generation instead of silently
attaching old validation to changed code. The generator does not run physics
simulations or refresh the evidence.

## Rebuild

A source archive includes selected benchmark reports, the frozen audit evidence,
the generated tables, plot data and compiled PDF,
so it can compile the LaTeX directly. Regenerating the historical audit
tables with runtime verification requires a Git checkout containing the
recorded original commit. In that checkout, use the standard library:

```sh
python3 paper/generate_results.py --historical-snapshot
python3 paper/generate_workflow.py --historical-snapshot
python3 paper/generate_throughput.py --historical-snapshot
```

Compile with Tectonic, which runs the required bibliography and reference
passes automatically:

```sh
tectonic paper/manuscript.tex
```

Alternatively, with a TeX installation providing the listed packages:

```sh
cd paper
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

The document uses `geometry`, `amsmath`, `amssymb`, `booktabs`, `graphicx`,
`hyperref`, `natbib`, `listings`, TikZ and PGFPlots. Figure sources are editable LaTeX;
the performance figure reads generated CSVs. Its bars span the minimum and
maximum of three trials, not confidence intervals. A standalone performance
figure can be built with:

```sh
tectonic paper/performance-figure.tex
```

To rerun the scientific comparisons, use the commands in the
[audit-fix record](../benchmarks/results/audit-fixes/README.md) and the
[validation guide](../docs/validation.md). Source comparisons need an external
compatible LAMMPS executable. Exact baseline comparisons need the specified
pre-audit installation and generated feature checkpoints. These large
resources remain checkout artifacts rather than runtime-wheel contents.

## Metadata and work before submission

The scientific draft and compiled figures are reviewable now. The authors
must supply their names, affiliations, corresponding-author details,
contributions, funding, acknowledgements and competing-interest declarations.
No author identity or declaration has been inferred from account or repository
information. A target journal has not been selected, so the manuscript uses
a neutral article format.

The public release identifier, archival DOI and distribution license need
confirmation for the final availability statement. The repository address
in the draft is taken from the configured development remote; it is not an
archival DOI or proof of a public release. The original short timing artifact
records CPU affinity but not CPU model. A production-performance claim would
need a new experiment with full hardware provenance and longer repeated runs.
The present paper explicitly limits its performance interpretation. New
longer benchmark results are recorded separately from the historical audit.
The sampled harmonic workflow is documented in `docs/scientific-example.md`;
its observations, seeds and runtime hashes are in
`benchmarks/results/harmonic-free-energy/results.json`. The two coarsest-step
full-sample intervals exclude the analytic value; the draft reports this
without selecting different seeds. `workflow-evidence.json` records the
input hash and nine sample-count/timestep summaries.

The tested runtime wheel is identified by SHA256
`60c125ca3f6b12caeff1dc9da963b72519ab060df8f6a7405c940148b2bb1135`.
The corresponding audited source archive is identified by SHA256
`8ccab964ac35cb518baba932525f03331fd9e529e9f0c461e821bc10cee38552`.
These identify the tested snapshot before this documentation/manuscript
addition; a later source archive has a different digest.
