# Copper native precision evidence

This archive contains the complete fixed cohort of per-parent analyses and receipts. `analysis.json.gz` and `collection.json.gz` decompress to the original reports byte for byte. The complete private raw-record/statistical check is `raw-verification.json.gz`.

Full source/native raw records are public only for:

- `lammps/warm-N864-dt0.002-r0`
- `native/warm-N864-dt0.002-r0`

All other full raw scalar series, coordinates, logs and checkpoints remain retained locally with the hashes in `receipts/`. This archive supports complete parent-inference reanalysis and independent decoding of its explicit raw subset. It does not provide complete public raw-to-curvature reanalysis. Native and source companion arms reuse the same sixteen new warm NPT parents; do not count them as extra independent preparations.

Verify from the identified source checkout with:

```bash
python -m benchmarks.publish_copper_precision verify --out benchmarks/results/copper-native-precision
```
