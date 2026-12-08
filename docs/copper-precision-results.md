# Copper precision outcomes

Complete fixed-endpoint studies; approximate pointwise t15 intervals. The original +/-0.2 GPa margin and all failed comparisons are retained. This report does not establish exact canonical sampling, bulk extrapolation or unique electronic mechanisms.

| Model and size | Full I, GPa [interval] | Interpretation |
|---|---|---|
| Mishin langevin N864 | -0.476 [-0.522, -0.430] | is resolved as nonzero |
| Mishin langevin N2048 | -0.513 [-0.569, -0.457] | is resolved as nonzero |
| Mishin nose_hoover N864 | -0.495 [-0.555, -0.435] | is resolved as nonzero |
| Universal-3 langevin N864 | -0.013 [-0.051, 0.025] | is practically small at the stated margin |
| Universal-3 langevin N2048 | 0.016 [-0.034, 0.066] | is practically small at the stated margin |

| Companion contrast | GPa [interval] | Criterion |
|---|---|---|
| late_minus_early native | 0.005 [-0.101, 0.111] | lies within the practical margin |
| late_minus_early lammps | -0.036 [-0.123, 0.050] | lies within the practical margin |
| native_minus_source  | 0.014 [-0.028, 0.055] | lies within the practical margin |

All state, route, size, sampler, cadence and half-window contrasts are in `copper-precision-outcomes.csv`. The source-led main study uses 64 new NPT parents and 576 NVT branches; the 32-case native/source companion reuses the sixteen new Mishin warm parents. It adds no independent parents across cohorts. Main and companion windows/timesteps differ and are not pooled.

The complete raw cohort is retained and independently checked locally. Public bundles distribute all parent analyses and an explicit full-raw subset; complete public raw-to-curvature reanalysis requires the remaining retained raw arrays. Individual movies illustrate recorded configurations, not sampling convergence or confidence-interval coverage.

![Complete microscopic interactions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-interaction.png)

![Fixed primary sensitivity comparisons](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-diagnostics.png)

![Recorded main A crystal motion](media/webgl/main-A.gif)

![Recorded main C crystal motion](media/webgl/main-C.gif)

The full videos retain all primary frames: [main A](media/webgl/main-A.mp4), [main C](media/webgl/main-C.mp4), [native warm](media/webgl/warm-native.mp4) and [source warm](media/webgl/warm-lammps.mp4). Each GIF shows the first 81 primary frames. No interpolation is used; motion illustrates a trajectory, not equilibration.

The current previews use the browser workbench's shaded WebGL renderer with
the same recorded coordinates, steps and times. [Rendering provenance](media/webgl/README.md)
identifies the source records and complete-frame verification.
