# Simulation videos and scientific figures

These visuals come from retained simulation coordinates and verified
analysis. Follow the study links for the models, protocols, complete
observations and interpretation.

## Recorded FCC copper trajectories

The four videos below show individual 864-atom NPT parents from the
[primary common-window copper study](copper-ensemble.md). Each retains all
81 saved coordinate frames, two ps apart, from 0 to 160 ps. They belong
to the primary cohort, separately from the later 800-ps diagnostic study.

| Mishin EAM1, 300 K | Mishin EAM1, 600 K |
| --- | --- |
| [![Recorded 300-K Mishin copper, animated preview](media/mishin-T300.gif)](media/mishin-T300.mp4) | [![Recorded 600-K Mishin copper, animated preview](media/mishin-T600.gif)](media/mishin-T600.mp4) |
| [Full MP4](media/mishin-T300.mp4) | [Full MP4](media/mishin-T600.mp4) |

| Universal-3, 300 K | Universal-3, 600 K |
| --- | --- |
| [![Final recorded universal-3 copper frame at 300 K](media/u3-T300.png)](media/u3-T300.mp4) | [![Final recorded universal-3 copper frame at 600 K](media/u3-T600.png)](media/u3-T600.mp4) |
| [Full MP4](media/u3-T300.mp4) | [Full MP4](media/u3-T600.mp4) |

Click a preview or MP4 link to open the full video. GIF previews loop at
20 frames/s (4.05 seconds); the original videos play at 24 frames/s
(3.375 seconds). These display durations differ from the 160-ps physical
interval. Particle radii are for display and periodic coordinates are
wrapped. The images illustrate selected trajectories; they do not measure
ensemble uncertainty, establish equilibration or classify defects.

## Heating, dilation and the stress observable

![Measured shear responses and path-dependent volume assignments for two copper potentials](../paper/copper-ensemble-paths.png)

The four states separate temperature and volume interventions. Transforming
the same loaded tensors changes the response and its volume assignment;
these fractions require a specified path and stress convention.
The [complete study](copper-ensemble.md) retains both implementations and
every parent interval.

## Curvature components and experimental context

![Thermal and mixed contrasts of gauge-invariant copper curvature components](../paper/copper-mechanism-components.png)

The explicit nonlinear-density term opposes softening between the own-volume
endpoints. The remaining regular term still contains embedding and pair
contributions. The [mechanism and sampling guide](copper-sampling.md)
explains why the complete microscopic interaction remains unresolved.

![Own-volume model shear responses compared with temperature-matched ultrasonic reference values](../paper/copper-ensemble-experiment.png)

The experimental symbols use the smoothed primary-report values at 300 and
600 K. The model intervals represent parent sampling; they are not combined
experimental-model confidence intervals. See the
[materials paper and supporting information](../paper/README.md).

## Longer Mishin sampling diagnostics

![Conditional 800-ps Mishin responses and half-window contrasts](../paper/copper-sampling-controls.png)

The upper panels compare curvature and source finite-strain responses; the
lower panels retain the registered late-minus-early intervals and the
+/-0.2-GPa band. Eight original parent clusters contribute to each condition.
The [completed diagnostic guide](copper-sampling.md#completed-conditional-study)
reports the small A amplitude effect, changed curvature across observation
windows, cadence sensitivity and inconclusive warm-window/size comparisons.
These measurements are separate from the 160-ps NPT videos above.

## Fluid free-energy sampling

![Paired alchemical schedules, adjacent overlap, free-energy endpoints and independent solver comparisons](../paper/followup-bridge-figure.png)

Four paired replicas compare nested state schedules and an adaptive
fifteen-state refinement. The [fluid study guide](bridge-refinement.md)
retains the original seven-state numerical mismatches and explains the
distinction between solving the finite-data equations and adequate sampling.
Coordinates were not retained for this collection, so this figure is an
analysis result rather than a simulation movie.

## Reproduce the previews

The full MP4s and posters retain their original archive bytes. GIFs render
the recorded coordinates with palette quantization and no interpolation.
The [media manifest](media/manifest.json) records input and output digests,
all source steps, frame rates and rendering versions. The
[frame-verification receipt](media/verification.json) records the complete
decoded-frame comparison.

From a full Git checkout with the matching sibling `matterweave-gui`
checkout and its optional Pillow dependency available:

```sh
PYTHONPATH=.:../matterweave-gui python3 devtools/build_science_media.py
PYTHONPATH=.:../matterweave-gui python3 devtools/build_science_media.py --verify
```

Verification decodes both GIFs and compares every frame with a fresh render
of its original coordinates. Existing different media are retained; choose
a fresh `--out` directory for a new rendering environment. The source archive
includes the displayed media and figures for offline reading. Complete raw
trajectories for regeneration remain in the repository evidence archives.
