# Publishing and checking precision evidence

Publication waits for all fixed-endpoint trajectories, the complete primary
analysis, and the independent raw-record/statistical verification. An
incomplete campaign cannot produce a passing publication receipt. Existing
evidence and earlier studies remain in place.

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
software. That reanalysis is distinct from the independent scalar statistical
implementation used for the complete local cohort.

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
