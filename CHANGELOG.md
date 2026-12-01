# Changes

## Unreleased changes after the audited 0.2.0 snapshot

- Package checks now cover Linux, macOS and Windows, Python 3.10 and 3.14,
  with and without NumPy. Installed tests use source-archive fixtures.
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
- Final release verification requires a successful twelve-job CI receipt
  for the exact commit, along with confirmed license and citation metadata.

## Audited 0.2.0 development snapshot - 2026-11-30

The runtime at `325212f1bc0cf823bf9f92ebb189d7e457ef6697` contains the
corrected MBAR convergence checks and range-preserving soft-core cell work.
The published audit records 2,387 tests, matched LAMMPS controls and exact
physical continuation checks. This is a historical validation snapshot,
not a tagged public release. See `paper/evidence.json` for input hashes.
