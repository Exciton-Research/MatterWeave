# Changes

## Unreleased changes after the audited 0.2.0 snapshot

- Explicit thermal-degree accounting supports conditional zero-momentum
  simulations while preserving the default full-3N convention. Matched
  source controls and exact restart checks cover the selected thermostats.
- Optional NumPy EAM evaluation accelerates supported periodic tabulated
  models. The scalar evaluator remains the reference; backend and neighbor
  settings survive checkpoint continuation.
- A copper temperature--volume study adds eight independent parents at
  three cell sizes, warm-at-cold-volume controls, complete observations,
  four recorded-coordinate movies, and a material article with separate
  Supporting Information.
- Desktop sampling diagnostics expose thermal counts, center momentum and
  kinetic variance. Streamed trajectory reading avoids repeated decompression
  during movie export.

- Portable local package checks support Python environments with and
  without NumPy. Installed tests use source-archive fixtures.
- Complete tutorials and local documentation links have committed checks.
  LAMMPS references work outside the parent source checkout.
- Native model constructor parameters are generated from all 273 registered
  styles. A backend support matrix identifies selected composition limits.
- Neighbor searches reuse type-pair cutoffs within each evaluation. Exact
  rational force sums are retained: a trial bounded-force accumulator
  introduced costly retries at symmetric configurations and was removed.
- Longer benchmark controls separate initialization, reference evaluation,
  integration, pressure reporting and JSON serialization, with hardware and
  runtime provenance.
- A sampled harmonic free-energy example compares independent replicas,
  sample counts and timesteps against an analytic partition ratio.
- An explicit NumPy soft-core LJ model accelerates ordinary float64 cells
  while retaining a reference fallback and the selected checkpoint model.
  Its validation includes 2,398 tests and 32 matched LAMMPS controls.
- An interacting-fluid study connects local pair structure, overlap and
  paired replica precision. The scientific manuscript centers this study;
  the software audit is retained as Supporting Information.
- A fixed fresh-seed follow-up adds 32-, 108- and 256-particle controls,
  structural thinning and trajectory-prefix analyses. The original small
  pilot's precision gain is not independently established at the new
  uncertainty; large-system weak connectivity and initialization
  discrepancies are retained with the data and discussed in the paper.
- GitHub Actions workflows and their remote release gate have been removed.
  Validation runs locally; release checks retain archive integrity, clean-tree
  and confirmed license/citation metadata requirements.

## Audited 0.2.0 development snapshot - 2026-11-30

The runtime at `325212f1bc0cf823bf9f92ebb189d7e457ef6697` contains the
corrected MBAR convergence checks and range-preserving soft-core cell work.
The published audit records 2,387 tests, matched LAMMPS controls and exact
physical continuation checks. This is a historical validation snapshot,
not a tagged public release. See `paper/evidence.json` for input hashes.
