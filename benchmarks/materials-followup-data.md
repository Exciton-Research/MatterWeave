# Complete precision and refined-salt follow-up evidence

This directory contains a separate fixed follow-up to the preceding
92-trajectory material campaign. Earlier data, force failures, inconclusive
comparisons, papers and movies remain unchanged.

| Evidence | Retained records |
| --- | --- |
| `native/` | All 96 scalar/RDF traces, summaries and final checkpoints; preparation traces where applicable; four selected coordinate histories |
| `initial-native-parents/` | All sixteen original salt endpoint checkpoints and original summaries |
| `source/` | All 32 source inputs, system data, console outputs, hot-stage traces/endpoints, scalar/structure/RDF records and compressed coordinate histories |
| `controls/` | Seven first-seed lower-temperature endpoint selections, matched source inputs/output, energy-gradient and both NVE-timestep records |
| `inputs/Si.sw` | Original pinned silicon potential, with its source header and unchanged bytes |
| `reference-build/` | Source revision, compiler/FFT context, executable identity and its unrelated pre-existing granular-wall audit patch |
| Root JSON/PDF/PNG files | Protocol/reference copies, seed intervals, every comparison, figures and evidence identities |

The 96 native trajectories comprise 32 fresh argon-scaled fluid, 32 fresh
polymer, sixteen fresh silicon and sixteen salt continuations. Fresh argon
and polymer use sixteen seed groups per state. Silicon and salt use four.
Salt continuations add zero new independent native parents. The independent
source cohort has four different seed groups shared across original/doubled
grids and temperatures; its 32 branches are not 32 independent groups.
Source queue records retain the scheduling of twelve disjoint existing
cases on four spare workers, with the same frozen collector and inputs.
They add no cases or independent groups.
The same spare workers then backfill twelve remaining fixed cases using
private output. Scheduling records identify completed cases supplied to
the main queue or any full duplicate replays retained locally. In-progress
main output is never overwritten, and duplicates never add seed groups.
Native scheduling records also identify sixteen already fixed 64-bead
cases collected on the same spare workers after source backfill. The
original native case list, producer and seed-group counts are unchanged.
Separate fluid queue records identify the thirty-two fixed fluid cases
collected on that spare capacity while long earlier jobs run. These are
members of the same 96-case native cohort, not additional trajectories.

Salt continuation primary time [4,12) ps is measured after the refined
restart and corresponds to original parent age [12,20) ps. Source primary
time is [10,40) ps after a separate 2 ps hot preparation. Native and source
preparations/windows differ. Their comparison is not a paired trajectory
or a pure engine-effect estimate. Native parent-to-continuation contrasts
change age and mesh together; the paired source-grid branches supply the
separate grid comparison. All physical salt parameters remain fixed.

`verification.json` identifies every retained file and the producers. Its
`passed` field denotes complete-cohort analysis and evidence identity,
not that every practical or physical comparison passes. Original per-case
summaries hash all original local artifacts; unselected native coordinates
and source binary restarts remain local. Source `configurations.dump.gz`
decompresses to the exact `configurations.dump` identity in its original
summary. No simulation coordinates are modified for publication.

All source coordinate histories support direct structural reanalysis;
all native final checkpoints support restoration. Four native histories
illustrate predetermined cases: 108-atom argon at 89.85 K, 512-bead melt at
T*=0.8 and 216-atom silicon at 295.65 K with fresh seed 202612081; refined
512-ion NaCl at 1300 K with original seed 202612071. These illustrations
add no independent groups. Other native histories can be regenerated.

All seed intervals are pointwise. The four targeted comparisons and
eighteen additional declared diagnostics retain their fixed margins.
There is no familywise error correction or pooling with older cohorts.
Experimental calibration context, model uncertainty and simulation seed
uncertainty remain separate. A small force residual does not establish
physical accuracy at other compositions, conditions or phases.

The [methods](../../../docs/materials-followup.md),
[complete results](../../../docs/materials-followup-results.md),
[article](../../../paper/materials-followup.pdf) and
[recorded movies](../../../docs/media/materials-followup/README.md) give
the scientific interpretation and reproduction commands. From the engine
checkout, reanalyze without rerunning dynamics:

```bash
python -m benchmarks.publish_materials_followup \
  --data benchmarks/results/materials-followup \
  --out build/materials-followup-reanalysis
```

To rerun native dynamics, the archived original salt checkpoints are in
`benchmarks/results/materials-followup/initial-native-parents`. Use that
directory for `--parents` and choose a new output directory. Use the pinned
`inputs/Si.sw` for `--si-potential`; its SHA256 is checked. LAMMPS is a separate
reference executable, identified by its digest and retained version output.
The array extra supplies NumPy; figures additionally need Matplotlib,
the PDF checks need PyMuPDF and the recorded movies need the sibling GUI's
media dependencies plus Playwright/Chromium.
