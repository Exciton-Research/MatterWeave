# Publishing and checking precision evidence

Publication waits for all fixed-endpoint trajectories, the complete primary
analysis, and the independent raw-record/statistical verification. An
incomplete campaign cannot produce a passing publication receipt. Existing
evidence and earlier studies remain in place.

## Checked-in evidence and compressed implementation gates

The completed main and native bundles are under
`benchmarks/results/copper-precision/` and
`benchmarks/results/copper-native-precision/`. All parent analyses and the
declared raw subset are distributed. The main implementation-gate text dumps
are stored losslessly in a separate archive to keep large trajectory text
out of Git diffs. After cloning, restore them before verifying the main bundle
or rebuilding its evidence-bound papers, from the repository root:

```bash
sha256sum -c benchmarks/archives/SHA256SUMS
tar -xzf benchmarks/archives/copper-precision-implementation-gates.tar.gz \
  -C benchmarks/results
python -m benchmarks.publish_copper_precision verify \
  --out benchmarks/results/copper-precision
```

The [archive manifest](../benchmarks/archives/copper-precision-implementation-gates.json)
records every member's original SHA-256 hash. Extracted bytes match the
original publication receipt; neither scientific observations nor registered
programs are rewritten. This archive contains implementation controls, not
the remaining full production raw cohort. The separate secondary bundle
contains the complete pressure-convention and density-displacement analyses.

## Publishing a newly completed cohort

```bash
python -m benchmarks.publish_copper_precision publish --kind main \
  --data build/copper-precision --analysis build/copper-precision-analysis \
  --verification build/copper-precision-verification.json \
  --gates build/copper-precision-registered-gates \
  --out benchmarks/results/copper-precision
python -m benchmarks.publish_copper_precision publish --kind native \
  --data build/copper-native-precision --analysis build/copper-native-precision-analysis \
  --verification build/copper-native-precision-verification.json \
  --gates build/copper-native-precision-registered-gates \
  --out benchmarks/results/copper-native-precision
python -m benchmarks.publish_copper_precision verify \
  --out benchmarks/results/copper-precision
```

The public bundle contains every per-parent case analysis and configuration
observation, every original case receipt, registered protocols, complete
collection/analysis reports, numerical gates, and the complete independent
private raw-verification receipt. The large JSON reports are gzip-compressed
without changing a decompressed byte. Source programs retain their original
registered hashes.

The full raw subset is fixed independently of outcomes. For the main study it
contains Mishin Langevin A and C at N864, replica zero. For the companion it
contains both engines at replica zero. These cases include all recorded
scalar values, coordinates, inputs, original compressed logs and terminal
checkpoints. Public verification independently decodes this subset and
reconstructs every primary parent-inference table with the frozen analysis
software. The loader restores the original NumPy float64 curvature scalars
before replaying that summary. JSON preserves their values but decodes them
as Python floats, whose reductions can round differently. Restoring scalar
types leaves every archived byte and numerical value unchanged; exact summary
and decision comparisons remain required. That reanalysis is distinct from
the independent scalar statistical implementation used for the complete local
cohort.

All remaining raw scalar series and coordinates are retained locally with
their hashes. They are not claimed to be publicly distributed. The bundle
therefore supports complete parent-inference reanalysis, but complete public
raw-to-curvature reanalysis requires the retained raw archive as well.
No external archive is uploaded by these commands.

Create a complete local tar archive, including preserved interrupted
attempts, after collection finishes:

```bash
python -m benchmarks.publish_copper_precision archive --data build/copper-precision \
  --out build/copper-precision-raw.tar
```

Its separate receipt records the file size and streaming SHA-256 digest.
The archive is kept outside Git. An archive checksum identifies retained
bytes; it is not a download location or evidence that those bytes are public.

## Checking completed cases during collection

Independent raw decoding and scalar-estimator checks can run as soon as each
case and its analysis are complete, without waiting for the whole campaign:

```bash
python -m benchmarks.copper_precision_audit --watch --workers 1 \
  --parent-verification build/copper-precision-final-parent-verification.json
```

This read-only consumer verifies the frozen programs and retains one hashed
audit per registered trajectory. It can import the exact current 64-parent
preflight instead of repeating those completed checks. All imported entries
retain that proof's hash. Native/source companion cases keep their original
parent linkage and never add independent preparations. An unchanged run can
use `--resume` with the same parent preflight. Without `--watch`, it audits
the currently available completed cases and reports an explicitly partial
status. Files still being written are left for a later poll.

The per-case checks cover original printed columns, coordinate decoding,
native endpoints and saved window/cadence estimators. They do not produce
partial interaction conclusions or replace the final complete-cohort
raw/statistical verifier. Its final interval counts and scientific outcomes
remain separate. Status and hashed receipts are retained under
`build/copper-precision-continuous-audit/`; failures preserve their evidence
and stop this consumer without changing a simulation.

The native endpoint check supports both checkpoint geometry representations:
orthogonal lengths in `settings.box` and an explicit `settings.cell` for a
tilted cell. An analytic free-particle pressure control covers both, with
the same endpoint tolerances. Restoring either representation does not alter
the recorded checkpoint or trajectory.
