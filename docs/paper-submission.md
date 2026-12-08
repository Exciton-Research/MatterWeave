# Focused molten-NaCl submission preparation

The [main manuscript](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/manuscript.pdf) asks whether the
finite-window density discrepancy of a recorded rigid-ion model persists
after electrostatic refinement. The
[supporting information](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/supporting-information.pdf)
retains every original comparison, every new window, model parameters,
measured bath variables and numerical-control context. The
[cover letter](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/cover-letter.md) and
[portable source bundle](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/submission-source.zip) are
prepared for author review. Nothing has been submitted.

The focused paper is a retrospective replication and numerical-resolution
study. It does not replace the preceding material reports or invent a new
mechanism. The original 128 trajectories and 22 decisions remain unchanged.
The new analysis adds no trajectories or independent seed groups.

## Scientific contribution and limits

The manuscript separates the absolute density discrepancy from the paired
grid response, averaging-window sensitivity, thermal secant, measured bath
variables and implementation checks. It retains four independent source
groups per state. Central intervals adjust for two stated fine-grid means;
the choice of central states remains retrospective. The other intervals
are pointwise, and overlapping windows are not independent.

A [2021 study](https://doi.org/10.3390/en14030746) already reports a
similarly sized rigid-ion density error. The paper makes no first-discovery
claim. The contribution is the independent controlled grid comparison and
complete seed/window evidence for this recorded Hamiltonian. Whether that
incremental contribution is sufficient for a journal is an editorial and
scientific judgment, not an automated verification result.

All seven original inconclusive comparisons remain in the SI: one fluid
pressure comparison, two silicon temperature comparisons and four native
salt density-window comparisons. Passing refined numerical force checks
does not establish equilibrium density, isolate polarization, or establish
accuracy for other materials and conditions.

## Target and author decisions

Molecular Simulation is the provisional target because its
[published scope](https://www.tandfonline.com/action/journalInformation?journalCode=gmos20&show=instructions)
includes applications and methodology in molecular simulation. This is a
recommendation, not a submission or an acceptance prediction. The exact
journal-specific instructions endpoint was inaccessible during automated
review; the submitting author must confirm the target and current format
requirements before upload.

Complete [author metadata](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/authors.json) with names in
order, affiliations, corresponding-author email, contributions, funding,
conflicts and confirmed software/data reuse licenses. No identity, funding
absence, conflict absence, copyright permission, DOI or coauthor consent is
inferred from an account name or repository URL.

The [publisher's AI policy](https://taylorandfrancis.com/our-policies/ai-policy/)
requires disclosure and human responsibility. A factual disclosure draft
is included; author verification remains pending. The manuscript's
scientific conclusions, references, originality, exclusive-submission
declaration and every author's approval require actual author review.
No program may fill those confirmations on the authors' behalf.

The original data are cited at immutable evidence revision `25f02ea`.
The separate analysis-code revision must also be pinned before upload.
A DOI can be recorded only after it has actually been issued. Public access
does not itself establish software or dataset reuse rights.

## Rebuild and verify locally

With Python 3.10+, Tectonic on PATH, the engine arrays extra, NumPy, SciPy,
Matplotlib and PyMuPDF installed, run from the engine checkout:

```bash
python ../../papers/build_salt_submission.py
```

Use `--tectonic /path/to/tectonic` if needed. The command reanalyzes the
published observations, generates the article and SI, compiles both PDFs,
checks signed numerical values and claim limits, and creates a portable
ZIP with local figure paths. It never sends files to a journal.

The [readiness receipt](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/readiness.json) separates
`technical_integrity_passed` from `ready_for_submission`. After genuine
author review and metadata completion, require the latter explicitly:

```bash
python ../../papers/build_salt_submission.py --require-ready
```

That command must fail while required author items are missing. The
[claim map](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/claims.json) records the limited conclusions
and every outstanding author item. The
[derived data](../benchmarks/results/salt-submission/README.md) include all
160 seed-window means and three vector/raster figures. The ZIP contains
the compiled PDFs, TeX sources, figures, cover letter and provenance.
Its source PDFs can be rebuilt outside the repository.

The historical material PDFs and the original adverse evidence are
protected. Their preservation and a package integrity pass do not constitute
external scientific review, peer review or acceptance.
