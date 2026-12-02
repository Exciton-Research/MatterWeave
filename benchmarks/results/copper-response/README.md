# Targeted copper response evidence

This archive complements `../copper-confirmation/` and `../copper-path/`.
Its frozen design is `paper/copper-response-protocol.json`: 120 matched
MatterWeave/LAMMPS run pairs, each 160 ps, retaining eight original parents
in each of three selected conditions. These controls reuse 24 parents;
they add no independent replicas. Primary averages use [64,160) ps.

`stress-conventions.json` separately transforms 202 saved strain pairs
from the earlier archives. All six original Cauchy four-corner reports
must reproduce exactly. The local second Piola transformation uses each
corner's own unsheared reference cell; it does not unload the solid.

`analysis.json` contains all condition summaries, parent-paired contrasts,
thermal diagnostics and the index of individual `case-analysis/*.json.gz`
records. `raw/` retains every run's scalar observations, inputs, receipts,
native checkpoint and configurational-curvature samples. `oracle/` and
`oracle.json` retain the independent static LAMMPS energy checks on 72
saved configurations. This checks the same affine simple-shear energy
derivative, rather than comparing differently defined Born tensors.

`evidence.json` hashes original bytes and maps losslessly compressed text
to its stored path. `verification.json` records complete-cohort gates,
exact reanalysis, all replayed prefixes and the unchanged runtime's earlier
four complete test matrices. `supplementary-execution.json` records eight
already planned cases executed by a second worker pool, not extra samples.

`execution-history/` preserves the initial sandbox socket failure and the
first collector report. One primary scheduling attempt encountered a case
directory still being completed by the supplementary pool. All 120 final
case receipts and their artifact hashes were checked before explicit
resume of the unchanged collector. Resume validated those same receipts
without rerunning dynamics; the failed attempt and recovery remain visible.

Finite-window fluctuation estimates may retain mean-centering bias. Their
2 fs comparison with 1 fs strain branches also changes timestep. The cold
C44 reference uses an earlier [32,96) ps window; new cold strain branches
measure C11/C12. Universal-3 endpoint component changes vary temperature
and volume together and are not a heating/dilation decomposition. Neither
an interval containing zero nor a longer trajectory proves equilibration.

See `docs/copper-response.md` for equations, results, qualifications and
local reproduction commands. The prior archives remain unchanged.
