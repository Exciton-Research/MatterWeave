# Simulation videos and scientific figures

These visuals come from retained simulation coordinates and verified
analysis. Follow the study links for the models, protocols, complete
observations and interpretation.

## Fixed fresh precision and refined salt thermal runs

The [latest follow-up](materials-followup-results.md) retains 96 native and
32 source control trajectories. Four predetermined native selections
use the current browser renderer and actual saved coordinates. Salt time
starts at the refined restart; add 8 ps for original parent age. Polymer
time is reduced tau. Targets label settings, not measured temperatures.

| 108-atom argon-scaled fluid, 89.85 K | 512-bead melt, reduced temperature 0.8 |
| --- | --- |
| [![Fresh argon precision run](media/materials-followup/argon.gif)](media/materials-followup/argon.mp4) | [![Fresh polymer shape run](media/materials-followup/polymer.gif)](media/materials-followup/polymer.mp4) |

| 216-atom silicon, 295.65 K | 512-ion NaCl, 1300 K, refined 96^3 mesh |
| --- | --- |
| [![Fresh silicon thermal run](media/materials-followup/silicon.gif)](media/materials-followup/silicon.mp4) | [![Refined salt thermal continuation](media/materials-followup/salt.gif)](media/materials-followup/salt.mp4) |

The [full movie record](media/materials-followup/README.md) gives exact
frame selections, times and verification. The MP4s include all selected
saved frames without interpolation; GIFs preview their first 81 frames.
Density, lattice, shape and numerical-control results remain separate from
these illustrations.

![Fixed fresh pressure, polymer window and size comparisons](../benchmarks/results/materials-followup/precision.png)

![Salt density, paired source grid response and liquid disorder](../benchmarks/results/materials-followup/salt-source.png)

## Fresh material states and sampling follow-ups

The [fresh campaign](materials-campaign-results.md) contains 92 thermal
trajectories with four independent seed groups per state. The current
browser renderer displays actual saved coordinates from five selected runs.
Temperature labels are targets; measured temperatures and all sampling
comparisons remain in the report.

| Argon-scaled fluid, target 119.8 K | Diamond silicon, target 900 K | Molten NaCl, target 1300 K |
| --- | --- | --- |
| [![Recorded argon-scaled fluid](media/materials-campaign/argon.gif)](media/materials-campaign/argon.mp4) | [![Recorded silicon](media/materials-campaign/silicon.gif)](media/materials-campaign/silicon.mp4) | [![Recorded molten NaCl](media/materials-campaign/salt.gif)](media/materials-campaign/salt.mp4) |

The [complete five-movie gallery](media/materials-campaign/README.md) also
includes refined 7.5 A-cutoff water and a fresh long-window polymer melt.
Silicon and salt movies retain their recorded changing cells. Polymer time
is reduced tau. Display radii and individual particle motion do not establish
equilibration, force-field accuracy or macroscopic transport.

## Aluminium, short-chain melts and rigid water

The [additional-system study](system-expansion-results.md) measures
fixed-volume thermal pressure, chain conformation and water's radial/angular
neighbors. It includes 48 independent primary runs, separately fixed longer
polymer continuations and water spatial-precision controls.

| FCC aluminium at 600 K | Eight-bead melt at reduced temperature 1.2 | Water at 350 K |
| --- | --- | --- |
| [![Recorded Al trajectory](media/system-expansion/aluminium-T600.gif)](media/system-expansion/aluminium-T600.mp4) | [![Recorded polymer continuation](media/system-expansion/polymer-T1p2.gif)](media/system-expansion/polymer-T1p2.mp4) | [![Recorded water trajectory](media/system-expansion/water-T350.gif)](media/system-expansion/water-T350.mp4) |

[All six movies, model/time definitions and rendering checks](media/system-expansion/README.md).
Polymer time is explicitly reduced tau. Movies retain the final window
endpoint, use arbitrary display radii and do not establish equilibration.

## Precision-study copper in the current WebGL renderer

These movies use the browser workbench's shaded WebGL particle renderer,
a fixed camera and recorded coordinates. Main A/C are 864-atom Mishin EAM1
source NVT trajectories at 300/600 K. They retain every primary frame from
800 to 2395 ps: 320 frames, 5 ps apart, at 20 display frames/s. The GIFs show
the first 81 frames, 800 to 1200 ps. The two warm companion movies each retain
192 frames from 640 to 1595 ps. No new simulations or parents were created.

| 300 K | 600 K |
| --- | --- |
| [![WebGL copper at 300 K](media/webgl/main-A.gif)](media/webgl/main-A.mp4) | [![WebGL copper at 600 K](media/webgl/main-C.gif)](media/webgl/main-C.mp4) |
| [Full MP4](media/webgl/main-A.mp4) | [Full MP4](media/webgl/main-C.mp4) |

Warm companions: [MatterWeave](media/webgl/warm-native.mp4) and
[LAMMPS](media/webgl/warm-lammps.mp4). The
[precision results](copper-precision-results.md) retain the statistical design,
parent-level intervals and unresolved comparisons.

## Recorded FCC copper trajectories

The four videos below show individual 864-atom NPT parents from the
[primary common-window copper study](copper-ensemble.md). Each retains all
81 saved coordinate frames, two ps apart, from 0 to 160 ps. They use the same
current WebGL renderer and belong to the primary cohort, separately from the
later 800-ps diagnostic study.

| Mishin EAM1, 300 K | Mishin EAM1, 600 K |
| --- | --- |
| [![WebGL Mishin copper at 300 K](media/webgl/mishin-T300.gif)](media/webgl/mishin-T300.mp4) | [![WebGL Mishin copper at 600 K](media/webgl/mishin-T600.gif)](media/webgl/mishin-T600.mp4) |
| [Full MP4](media/webgl/mishin-T300.mp4) | [Full MP4](media/webgl/mishin-T600.mp4) |

| Universal-3, 300 K | Universal-3, 600 K |
| --- | --- |
| [![WebGL universal-3 copper at 300 K](media/webgl/u3-T300.gif)](media/webgl/u3-T300.mp4) | [![WebGL universal-3 copper at 600 K](media/webgl/u3-T600.gif)](media/webgl/u3-T600.mp4) |
| [Full MP4](media/webgl/u3-T300.mp4) | [Full MP4](media/webgl/u3-T600.mp4) |

Click a preview to open its MP4. These new movies and previews use 20 display
frames/s; the complete 81-frame NPT movies last 4.05 seconds. Display duration
is separate from physical time. Periodic coordinates wrap into the recorded
cell. Particle radii are arbitrary; positions are not interpolated. Individual
crystal motion does not establish equilibration, identify defects or quantify
ensemble uncertainty. The [rendering record](media/webgl/README.md) identifies
all source frames and checks video decoding against actual browser renders.

## Heating, dilation and the stress observable

![Measured shear responses and path-dependent volume assignments for two copper potentials](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-ensemble-paths.png)

The four states separate temperature and volume interventions. Transforming
the same loaded tensors changes the response and its volume assignment;
these fractions require a specified path and stress convention.
The [complete study](copper-ensemble.md) retains both implementations and
every parent interval.

## Curvature components and experimental context

![Thermal and mixed contrasts of gauge-invariant copper curvature components](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-mechanism-components.png)

The explicit nonlinear-density term opposes softening between the own-volume
endpoints. The remaining regular term still contains embedding and pair
contributions. The [mechanism and sampling guide](copper-sampling.md)
explains why the complete microscopic interaction remains unresolved.

![Own-volume model shear responses compared with temperature-matched ultrasonic reference values](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-ensemble-experiment.png)

The experimental symbols use the smoothed primary-report values at 300 and
600 K. The model intervals represent parent sampling; they are not combined
experimental-model confidence intervals. See the
[materials paper and supporting information](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md).

## Longer Mishin sampling diagnostics

![Conditional 800-ps Mishin responses and half-window contrasts](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-sampling-controls.png)

The upper panels compare curvature and source finite-strain responses; the
lower panels retain the registered late-minus-early intervals and the
+/-0.2-GPa band. Eight original parent clusters contribute to each condition.
The [completed diagnostic guide](copper-sampling.md#completed-conditional-study)
reports the small A amplitude effect, changed curvature across observation
windows, cadence sensitivity and inconclusive warm-window/size comparisons.
These measurements are separate from the 160-ps NPT videos above.

## Fluid free-energy sampling

![Paired alchemical schedules, adjacent overlap, free-energy endpoints and independent solver comparisons](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/followup-bridge-figure.png)

Four paired replicas compare nested state schedules and an adaptive
fifteen-state refinement. The [fluid study guide](bridge-refinement.md)
retains the original seven-state numerical mismatches and explains the
distinction between solving the finite-data equations and adequate sampling.
Coordinates were not retained for this collection, so this figure is an
analysis result rather than a simulation movie.

## Reproduce the previews

The current README/gallery movies are in `docs/media/webgl`. Their
[verification receipt](media/webgl/verification.json) records source hashes,
exact frame/time lists, decoded frame counts and comparison with the actual
WebGL renders. The archived original media and their scientific receipts
retain their original bytes.

With the sibling GUI checkout, its frontend development dependencies,
Playwright/Chromium and the media/array extras installed:

```sh
python devtools/render_webgl_media.py --out build/new-webgl-media
```

Choose a fresh output directory. The command uses the unchanged browser
`ParticleScene` renderer, preserves every recorded frame and verifies MP4
frame counts and sampled decoded pixels. It creates new presentations of
existing trajectories; it does not advance any simulation or create new
scientific replication. See [the rendering guide](media/webgl/README.md).
