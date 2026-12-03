# Fresh common-window copper confirmation

All 224 declared native/LAMMPS pairs are complete and verified. The two
original copper tabulations use matched 864-atom cells, eight independent
parents per reference temperature and model, 160-ps runs and the common
[64,160) ps analysis window. There are 32 new parents and 35.84 ns per
engine; no old parent or trajectory prefix is counted as new replication.

`verification.json` reproduces every original digest, all 5184 configuration
sweeps, the complete statistical analysis and 960 source energy/virial
observations at 64 selected configurations. Eight deterministic implementation
controls and four real recorded-coordinate movies are retained. Exact checks
use the recorded Python/NumPy and extended-precision environment.

## Finite-strain temperature and volume paths

A=(300 K,V300), B=(600 K,V300), C=(600 K,V600), D=(300 K,V600).
A/B share cold parents; C/D share independent warm parents. Source branches
share the native reference cells, while source NPT expansion is separately
measured from matched initial states. It adds no independent parents.
Brackets below are pointwise approximate 95% parent intervals with uncalibrated
coverage. Ratios retain joint covariance and are never clipped.

| Potential | Engine | Stress | C-A (GPa) | Volume share original | Volume share reverse | Interaction (GPa) |
|---|---|---|---|---|---|---|
| Universal-3 | MatterWeave | Cauchy | -7.225 [-7.252, -7.198] | 0.5680 [0.5649, 0.5710] | 0.5664 [0.5641, 0.5687] | -0.011 [-0.044, 0.021] |
| Universal-3 | MatterWeave | Second Piola | -7.224 [-7.251, -7.197] | 0.8351 [0.8325, 0.8377] | 0.8373 [0.8344, 0.8401] | 0.016 [-0.015, 0.046] |
| Universal-3 | LAMMPS | Cauchy | -7.206 [-7.224, -7.188] | 0.5678 [0.5658, 0.5699] | 0.5667 [0.5649, 0.5684] | -0.009 [-0.030, 0.013] |
| Universal-3 | LAMMPS | Second Piola | -7.208 [-7.226, -7.191] | 0.8357 [0.8342, 0.8372] | 0.8377 [0.8360, 0.8395] | 0.015 [-0.003, 0.032] |
| Mishin EAM1 | MatterWeave | Cauchy | -6.776 [-6.799, -6.753] | 0.6393 [0.6370, 0.6416] | 0.5694 [0.5676, 0.5712] | -0.474 [-0.498, -0.449] |
| Mishin EAM1 | MatterWeave | Second Piola | -6.780 [-6.804, -6.756] | 0.9352 [0.9324, 0.9380] | 0.8679 [0.8658, 0.8700] | -0.456 [-0.482, -0.431] |
| Mishin EAM1 | LAMMPS | Cauchy | -6.782 [-6.817, -6.746] | 0.6385 [0.6355, 0.6416] | 0.5672 [0.5643, 0.5702] | -0.484 [-0.520, -0.447] |
| Mishin EAM1 | LAMMPS | Second Piola | -6.782 [-6.818, -6.745] | 0.9337 [0.9304, 0.9369] | 0.8657 [0.8616, 0.8698] | -0.461 [-0.500, -0.422] |

## Curvature and convergence

The energy and conjugate-virial estimates use primary h=1e-4. The analytic
estimate includes the original-cutoff boundary with primary shell half width
0.003 angstrom. Every one of the five increments and five shell widths remains
in `analysis.json` and each compressed `curvature-cases/` record. The dense
potential-virial variance uses 480 samples per parent; curvature uses 48
configurations in the same primary window. They are not independent parents.

| Potential | Corner | Finite strain (GPa) | Energy (GPa) | Virial (GPa) | Analytic + shell (GPa) | Checks within margin |
|---|---|---|---|---|---|---|
| Universal-3 | A | 69.025 [69.016, 69.035] | 69.087 [68.942, 69.232] | 69.097 [68.957, 69.237] | 69.114 [68.972, 69.255] | 6 / 6 |
| Universal-3 | B | 65.904 [65.885, 65.923] | 65.819 [65.382, 66.255] | 65.772 [65.302, 66.242] | 65.790 [65.328, 66.251] | 6 / 6 |
| Universal-3 | C | 61.801 [61.776, 61.826] | 61.704 [61.248, 62.160] | 61.721 [61.284, 62.158] | 61.716 [61.319, 62.113] | 6 / 6 |
| Universal-3 | D | 64.933 [64.923, 64.943] | 64.948 [64.797, 65.098] | 64.937 [64.773, 65.101] | 64.929 [64.771, 65.086] | 6 / 6 |
| Mishin EAM1 | A | 71.714 [71.702, 71.727] | 71.907 [71.737, 72.077] | 71.907 [71.737, 72.077] | 71.907 [71.737, 72.077] | 6 / 6 |
| Mishin EAM1 | B | 69.271 [69.262, 69.279] | 69.109 [68.611, 69.607] | 69.109 [68.611, 69.607] | 69.109 [68.611, 69.607] | 6 / 6 |
| Mishin EAM1 | C | 64.939 [64.920, 64.958] | 64.952 [64.527, 65.377] | 64.952 [64.527, 65.377] | 64.952 [64.527, 65.377] | 6 / 6 |
| Mishin EAM1 | D | 67.856 [67.845, 67.868] | 68.008 [67.862, 68.155] | 68.008 [67.862, 68.155] | 68.008 [67.862, 68.155] | 6 / 6 |

8 / 8 conditions meet all six declared cross-route numerical diagnostics;
8 / 8 meet the five checks in the MD protocol. A decision requires the
whole paired parent interval inside +/-0.2 GPa. Numerical failures are retained
scientific results and limit converged component allocation; they are not
publication filters, equilibration certificates or calibrated coverage claims.
The finite-strain and configurational definitions remain distinct.

## Independently evaluated NPT expansion

| Potential | Engine | Mean a300 (angstrom) | Mean a600 (angstrom) | Log expansion (1e-6 / K) |
|---|---|---|---|---|
| Universal-3 | MatterWeave | 3.632745 | 3.651902 | 17.532 [17.510, 17.554] |
| Universal-3 | LAMMPS | 3.632754 | 3.651920 | 17.540 [17.505, 17.575] |
| Mishin EAM1 | MatterWeave | 3.631853 | 3.650567 | 17.132 [17.095, 17.169] |
| Mishin EAM1 | LAMMPS | 3.631859 | 3.650551 | 17.112 [17.082, 17.141] |

Lattice columns are pooled means of eight parent means, not the actual common
cell of every branch. Each branch uses its parent's mean-length reference.
Expansion intervals propagate independent cold/warm parent-group variance.

## Original observations and reproduction

`evidence.json` maps every original file digest and lossless text-storage path.
`raw/` retains all 224 native checkpoints, scalar CSVs, matched source inputs
and console observations. Unstrained branches retain all 81 configurations and
801 potential-virial records, including values outside the primary window.
`oracle/` retains every systematic source input and result. `implementation-gates/`
contains the eight original short implementation controls.

`storage-history/` preserves the publication manifest and verification before
the eight control-coordinate dumps were additionally gzip-compressed. The
current evidence records each storage mapping, original digest and compression
program hash. Complete verification repeats after this lossless storage step.

`media/` contains u3-T300, u3-T600, mishin-T300 and mishin-T600 MP4s, posters,
source-step receipts and the rendering manifest. Every movie visits all 81
recorded NPT frames from 0 to 160 ps without interpolation. Decoded frame counts,
source hashes and final checkpoint positions are checked. Display duration is
not physical simulation time, and individual movies do not demonstrate ensemble
uncertainty or equilibration.

Full raw observations and movies are checkout evidence; source distributions
retain this guide and selected summaries rather than this complete archive.
From the engine checkout, with the recorded numerical environment and optional
scientific/media dependencies available, reverify without rerunning MD:

```bash
python -m benchmarks.publish_copper_ensemble \
  --verify --dest benchmarks/results/copper-ensemble --workers 8
```

Collection and regeneration commands, derivative equations, source conventions
and scope are in `docs/copper-ensemble.md` and the material article and supplement.
Native curvature curves are not source fluctuation trajectories. The primary
ultrasonic reference uses smoothed 300/600-K author-report values; its uncertainty
coverage and endpoint covariance are kept separate from model sampling intervals.
