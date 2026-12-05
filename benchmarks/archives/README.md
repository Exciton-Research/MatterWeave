# Compressed copper implementation controls

`copper-precision-implementation-gates.tar.gz` retains the main precision
study's 49 implementation-control files. The archive preserves their original
bytes, including large source coordinate dumps, without adding expanded
trajectory text to Git diffs. Its member hashes are listed in
`copper-precision-implementation-gates.json` and match the original published
evidence manifest.

From the repository root, restore these controls before checking or rebuilding
the main precision evidence:

```sh
sha256sum -c benchmarks/archives/SHA256SUMS
tar -xzf benchmarks/archives/copper-precision-implementation-gates.tar.gz \
  -C benchmarks/results
python -m benchmarks.publish_copper_precision verify \
  --out benchmarks/results/copper-precision
```

Extraction restores `benchmarks/results/copper-precision/implementation-gates/`.
All per-parent analyses, original receipts and the two explicitly published
production raw examples are stored directly in that result bundle. The
complete production raw cohort remains a separate local archive; this gate
archive does not make that remaining cohort publicly available.

These files are research checkout resources, outside the installed engine's
runtime dependencies. Earlier evidence and intervals remain unchanged.
