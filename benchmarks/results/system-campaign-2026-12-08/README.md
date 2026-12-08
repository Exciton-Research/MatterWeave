# Broad bundled-system campaign

All 277 example JSON configurations were exercised through the CLI. The first
pass had 270 successes and seven missing external parameter paths. After the
paths were repaired, the seven follow-ups passed. No model parameter or
numeric threshold was changed.

See the [methods and interpretation](../../../docs/system-campaign.md),
[complete case table](cases.csv), and [full report](results.json).
The report retains the initial failures and identifies every final observation.
Raw stdout, stderr, checkpoints and exact driver versions remain local under
the two `build/system-campaign-2026-12-08*` directories.
