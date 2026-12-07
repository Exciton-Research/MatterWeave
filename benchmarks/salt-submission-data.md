# Retrospective analysis for the focused molten-NaCl manuscript

This is a derived analysis of the complete, unchanged
[material follow-up](../materials-followup/README.md). It adds no trajectories,
independent groups or replacement decisions. Four source seed groups are
shared across size, temperature and grid branches.

`results.json` retains all forty state/window combinations, all eight
source half-window contrasts, both central density intervals and all four
paired thermal responses. `seed-window-means.csv` provides every contributing
seed mean. Central density intervals use a Bonferroni Student construction
for two stated 512-ion fine-grid means; the choice of central states is
retrospective. All other intervals are pointwise. Overlapping windows are
dependent and do not increase the independent sample count.

The approximately 1% reference band is historical calibration context,
not a random confidence interval. Finite-window discrepancies do not prove
equilibrium density or identify polarization, cutoff error, or any other
microscopic cause. The original 22 declared comparisons remain unchanged.

Reproduce from the engine checkout with the scientific dependencies installed:

```bash
python -m benchmarks.analyze_salt_submission --out build/salt-reanalysis
python paper/generate_salt_submission.py
```

See the [submission preparation guide](../../../docs/paper-submission.md)
for the manuscript, supporting information, citations and outstanding
author-supplied metadata. The verification receipt checks evidence identity;
it does not establish publication novelty, editorial acceptance or author approval.
