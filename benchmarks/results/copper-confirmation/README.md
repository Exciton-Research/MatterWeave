# Momentum-controlled FCC copper temperature--volume study

The frozen protocol covers 48 NPT parents and 348 strained NVT branches per
implementation: 396 native and 396 matched LAMMPS trajectories. Eight
independent parents at each size/temperature supply every primary estimate.
All cases completed; no successful seed was substituted or excluded.

- Sizes: 108, 256 and 864 atoms; temperatures: 300 and 600 K.
- NPT: 64 ps; primary [16,64) ps. NVT: 48 ps; primary [16,48) ps.
- Timestep: 2 fs. Scalars every 0.05 ps; selected coordinates every 0.2 ps.
- Time: 19.776 ns per engine. Scalars: 395916 rows per engine before window
  selection, 268800 in the primary windows.
- Thermal count: 3N-3; initial center velocity projected once; Langevin
  noise has zero net force. Explicit degree accounting alone removes no momentum.
- Twelve deterministic momentum/source controls, six timestep pairs,
  nine serial throughput pairs and six scalar/NumPy probe pairs are retained.

`verification.json` records exact complete-cohort reanalysis, all original
receipt checks and the four movies' decoded frame counts. `evidence.json`
identifies the 3944 data/derived/media artifacts present at publication.
This README documents that evidence and is not an original observation.

`raw/` retains every scalar series, native final checkpoint, initial phase,
source input and original completion receipt. Initial JSON, source data
and console screens are losslessly gzipped; receipt hashes apply to their
decompressed bytes. `case-analysis/` contains detailed per-case means,
blocks, halves and correlation diagnostics. `analysis.json` retains group
estimates and all eight parent stiffnesses. `summary.json` opens in the
separate desktop's Experiments tab; recorded cases also open trajectories.

Native NPT parents define the common reference cells and starting phases
for both programs' strain branches. Each reference volume cubes that
parent's mean instantaneous lattice length; it is not mean(V). The source
NPT series separately measures expansion. Temperature groups are disjoint;
warm-at-cold-volume branches share their cold parent's cell and phase.
Shared-parent covariance is retained in the temperature/volume partition.

The four MP4 files show every native recorded frame without interpolated
dynamics. NPT movies have 321 frames over 64 ps; shear NVT movies have 241
frames over 48 ps. At 16 display frames/s these last 20.0625 or 15.0625 s.
V300 and V600 distinguish the two 600-K shear reference-volume preparations.
Sidecar JSON records source steps, rendering choices and coordinate hashes.
PNG posters show their actual final recorded frames.

At 864 atoms, native C44 changes by -7.198 GPa: -3.106 GPa from heating at
V300 and -4.092 GPa from dilation at 600 K. The specified-path dilation
fraction is 0.568 [0.561,0.576]. The expansion coefficient is
17.556 [17.493,17.618] x 10^-6/K. Intervals are approximate, pointwise,
eight-parent intervals with uncalibrated coverage. The study guide and
paper retain every tensor component and both implementations.

Small-cell window shifts and two native/source component intervals that
exclude zero remain visible. One classical potential, finite strains,
finite cells and finite windows delimit interpretation. Short deterministic
agreement, archive integrity and suppressed center motion do not establish
ensemble equivalence, equilibration or universal material accuracy. The
volume partition follows the specified path and includes possible prestress.

For reproduction, see `docs/copper-confirmation.md`,
`paper/copper-confirmation-protocol.json`, `benchmarks/copper_confirmation.py`,
`benchmarks/copper_confirmation_analysis.py` and
`benchmarks/publish_copper_confirmation.py`. Use fresh build directories;
retain original failures and all repeats. Full observations and movies are
checkout evidence, not part of the installed engine wheel. The separate
`../copper-eam-validation/` record distinguishes the production runtime
from the later input-parser-only correction.
