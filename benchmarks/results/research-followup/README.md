# Thermal diagnosis, overlap refinement and static copper

These are measured simulation records and explicitly labeled static material
calculations. All planned cases are retained. Artifact verification is not a
claim that every estimator or physical prediction is accurate.

| Collection | Recorded work | Main result and boundary |
| --- | --- | --- |
| `thermal/` | 48 runs, 100 time units, six replicas per condition | Late LJ group means 1.5964-1.5969; target 1.6 is inside each descriptive replica interval |
| `continuation/` | Continue the three exact original offset-producing checkpoints | Original mean 1.6276 becomes 1.5924 over [20,100), with interval [1.5709,1.6139]; conditional diagnostic after cohort selection |
| `bridge_eleven/` | 44 fresh trajectories at N=256 | Eleven/eight-state independent matches 4/4; seven-state matches 0/4; a remaining 0.4-to-0.6 bottleneck is visible |
| `bridge_fifteen/` | 16 new trajectories plus 44 exact replays | Minimum adjacent overlaps 0.054-0.107, exceeding the preset 0.01 target; full-grid matches 4/4; nested seven-state matches remain 0/4 |
| `copper/` | 94 matched native/LAMMPS static configurations | Stable cubic response under one fitted EAM model, with physical differences from experimental temperature context |

The fifteen-state mean excess Helmholtz energy per particle is -0.3064, with
an approximate four-replica Student interval [-0.3171,-0.2957]. Common-window
selection strides are fixed to the earlier eleven-state analysis. All
217,800 retained scalar, energy and structure values match exactly on replay;
the retained eleven-state endpoint estimates are unchanged. Replays are not
additional independent replicas. The expanded grid was chosen after the
eleven-state results and is an explicitly adaptive experiment, not independent
confirmation of a globally optimal grid. Absolute free-energy accuracy and
calibrated interval coverage remain unestablished.

## Source and data identity

Each group retains its committed protocol and collection environment. The
thermal/eleven-state design was committed as `3d45d14`, copper as `1afcfe8`,
original-checkpoint continuation as `ba80f9d`, and the adaptive refinement as
`4e22c83`, all before their respective collections. Runtime modules are
unchanged across the studies. The original frozen 192-trajectory confirmation
and its eight coarse default independent mismatches remain separate records.

Complete scalar observations for all 48 thermal runs and all three original
continuations are under `raw/` within their groups. Complete multistate
observations and structural histograms are retained for both bridge grids.
CSV data are gzip-compressed without changing their decompressed bytes.
Original full-content hashes remain in the source receipts and reports.
`evidence.json` indexes the published artifacts; `verification.json` reports
independent file, endpoint and decoded-video checks.

The copper records include all energy/force/pressure source residuals, force
derivatives, equilibrium probes, strain-amplitude routes and cell sizes. Its
experimental point values retain the original citation, table, temperatures
and unit conversion. Static zero-temperature predictions and ultrasonic
measurements are distinct physical contexts. Elastic constants were fitting
targets for this potential family; this is not held-out force-field validation.

## Desktop inspection and videos

Open a group's `summary.json` in MatterWeave desktop. Compressed measurements
and selected compressed trajectories open directly. Thermal and continuation
records carry their declared analysis windows. Select matching replica IDs
to compare curves; mixed conditions do not receive an aggregated interval.

The free-energy table shows the multistate endpoint. Opening one of its cases
shows lambda=0.3 scalar sampling observations, not an instantaneous free energy.
Coordinates were not retained in those multistate collections.

The copper views are static configuration series at 108 and 256 atoms. Their
indices are not molecular-dynamics time. Observable names and units are
explicit. The two movies are actual dynamic coordinate recordings:

- `thermal/lj-dt0.001-from0.2-r0.mp4`: 201 recorded frames, 16.75 display seconds.
- `continuation/temperature-r0-from0.2-to1.6.mp4`: 261 recorded frames, 21.75 display seconds.

Each movie has its compressed coordinate source, final-frame image and JSON
receipt with source hash, source steps and camera. There is no interpolated
dynamics. Display frame rate is independent of simulation time, and recording
gaps can differ. Display radii are arbitrary. The continued movie's final
coordinates match its saved checkpoint exactly.

## Reproduce

The collection programs are `benchmarks.research_followup`,
`benchmarks.thermal_continuation`, `benchmarks.bridge_refinement` and
`benchmarks.copper_elasticity`. Their guides are `docs/thermal-followup.md`,
`docs/bridge-refinement.md` and `docs/copper-elasticity.md`. Use fresh output
directories and the recorded numerical environment for an exact historical
comparison. Bulk raw outputs remain in ignored local build directories.

For statistical reanalysis of published data, copy the relevant group to a
disposable directory and decompress its CSV files with `gzip -dk`. Run
`python3 -m benchmarks.followup_analysis thermal --data COPY` or the analogous
`bridge` command. The published-data marker verifies complete observation
hashes without pretending that unpublished coordinate series are present.

From the engine checkout, verify all published evidence and rebuild figures:

```sh
python3 -m benchmarks.verify_followup benchmarks/results/research-followup
python3 paper/generate_followup.py
tectonic paper/manuscript.tex
tectonic paper/software-validation.tex
tectonic paper/copper-elasticity.tex
```

Movie verification uses the separate desktop's optional media dependencies.
Scientific figures and TeX tables derive from these records; their digest map
is `paper/followup-evidence.json`. Authors and publication metadata remain
pending in the working manuscripts.
