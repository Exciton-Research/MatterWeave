# MatterWeave

MatterWeave is a Python engine for classical particle dynamics. A particle
can represent an atom, a coarse-grained bead, a sphere or a rigid body.
Compose explicit interactions, run simulations, analyze physical observations
and continue saved array-backed runs.

The [focused molten-NaCl manuscript](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/manuscript.pdf) and
[supporting information](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/submission/supporting-information.pdf) now
separate the density discrepancy from numerical and window sensitivity.
The [submission guide](docs/paper-submission.md) gives the author-review
package and the metadata and confirmations still needed before submission.

[![Recorded refined-mesh molten NaCl continuation in the browser renderer](docs/media/materials-followup/salt.gif)](docs/media/materials-followup/salt.mp4)

The [fixed precision and salt follow-up](docs/materials-followup-results.md)
adds 80 fresh native trajectories, sixteen refined salt thermal continuations
and 32 LAMMPS salt controls from four source seed groups. Three of the four
targeted comparisons meet their unchanged practical bounds; the remaining
fluid pressure comparison is inconclusive. All four native salt density-window
checks also remain inconclusive.
Independent fine-grid source calculations retain about a 6.5%
density deficit relative to experiment. All original evidence remains
separate. The [article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-followup.pdf),
[methods](docs/materials-followup.md) and
[four recorded movies](docs/media/materials-followup/README.md) report measured
bath variables, salt density/structure and every numerical or practical limit.

The [fresh-material campaign](docs/materials-campaign-results.md) adds 92
thermal trajectories across argon-scaled fluid, silicon, molten NaCl,
refined rigid water and freshly prepared polymer melts. It compares fluid
properties with a matched NIST model and silicon/salt predictions with
experimental references, while retaining every water/polymer sampling check.
See the [five new simulation movies](docs/media/materials-campaign/README.md),
[fixed methods](docs/materials-campaign.md) and
[scientific report](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-campaign.pdf) for measured results and limits.

[![Recorded FCC copper at 600 K: precision-study preview](docs/media/webgl/main-C.gif)](docs/media/webgl/main-C.mp4)

Recorded FCC copper: Mishin EAM1, 864 atoms, 600 K, source NVT replica 0.
The precision-study preview shows the first 81 primary frames from
800 to 1200 ps at 20 frames/s. The full video retains all 320 primary frames.
[Full MP4](docs/media/webgl/main-C.mp4) |
[Simulation videos and scientific figures](docs/gallery.md).

[![Rigid water at 350 K in the current WebGL renderer](docs/media/system-expansion/water-T350.gif)](docs/media/system-expansion/water-T350.mp4)

New [aluminium, polymer and water studies](docs/system-expansion-results.md)
add 48 independent primary trajectories across two sizes and temperatures,
with matched source calculations, longer chain-relaxation measurements and
electrostatic precision controls. See the
[six recorded simulation movies](docs/media/system-expansion/README.md) and
[scientific study report](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/system-expansion.pdf) for the observations
and their stated sampling limits.

These movies now use the browser workbench's WebGL renderer.
[Watch the interactive browser workflow (MP4)](docs/browser-workbench/walkthrough.mp4)
for run controls, playback, model building and analysis.

The project supports a defined set of physics and workflows. LAMMPS provides
reference calculations for comparable models. Supported combinations, bounds
and intentional differences are documented in [native coverage](docs/native-coverage.md).

Start with the [user guide](docs/user-guide.md) or browse the
[documentation index](docs/README.md). The [scientific working papers](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md)
and [studied-system guide](docs/studied-systems.md) identify model choices,
tested conditions and scientific evidence. The papers
report interacting-fluid free energies and FCC copper response, with
recorded protocols, observations and limitations. The
[copper temperature--volume study](docs/copper-confirmation.md) connects
eight-parent material measurements, matched calculations, fixed-volume
controls and four recorded simulation videos. The
[reverse-path and convergence follow-up](docs/copper-path.md) adds 544 matched
case pairs, direct prestress controls, a larger crystal, a second copper
potential and two more recorded movies. Both specified paths and every
original diagnostic remain available.
The larger universal-3 cell retains overlapping shear volume shares along
both routes, while Mishin EAM1 gives a resolved difference between them.
These results describe the specified models and loaded Cauchy-stress responses.
The [stress-convention analysis](docs/copper-response.md) transforms the same
saved states to second Piola stress: universal-3 shear volume shares change
from about 57% to 84%, while Mishin retains unequal path assignments.
Both measures retain the original loads, parents and Cauchy results.
Targeted 160-ps controls and an independent configurational shear estimate
add sampling checks; a separate static diagnosis exposes universal-3
cutoff sensitivity that limits interpretation of its curvature components.
The [fresh common-window confirmation](docs/copper-ensemble.md) uses 32 new
864-atom parents and 224 matched pairs, with every state measured over the
same [64,160) ps window. Independent energy, virial and analytic cutoff-aware
derivatives retain all increments and numerical diagnostic outcomes. Four
additional movies show actual new NPT coordinates. The material article
distinguishes temperature-matched ultrasonic reference values from numerical
implementation checks; detailed controls remain in its supplement.
The [diagnostic follow-up](docs/copper-sampling.md) records a conditional
800-ps sampling, thermostat, timestep and strain-amplitude study: all 152
branches are complete and reuse the original Mishin A/C parents. The small A
amplitude effect and changed native curvature across windows leave distinct
sampling questions; the warm native window and larger-cell comparisons remain
inconclusive at the declared margin. A completed exploratory split of the original
curvature shows that the explicit nonlinear-density term opposes heating-induced
softening. The remaining regular term retains embedding and pair contributions;
the complete microscopic interaction was unresolved in that earlier cohort.

<!-- copper-precision-results:start -->
The [independent precision studies](docs/copper-precision-results.md) have completed 64 fresh NPT preparations, 576 source four-corner branches and 32 native/source warm branches. The complete results retain the original margin and every inconclusive comparison. The companion reuses sixteen main warm parents. Full parent analyses and an explicit raw subset are published; the remaining full raw arrays are retained locally by hash.

![Full microscopic four-corner interactions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-interaction.png)

![Recorded 300 K primary crystal motion](docs/media/webgl/main-A.gif)

![Recorded 600 K primary crystal motion](docs/media/webgl/main-C.gif)

These GIFs show the first 81 recorded primary frames, without interpolation.
Full WebGL videos: [300 K](docs/media/webgl/main-A.mp4),
[600 K](docs/media/webgl/main-C.mp4),
[native warm](docs/media/webgl/warm-native.mp4) and
[source warm](docs/media/webgl/warm-lammps.mp4).
The [results and interpretation](docs/copper-precision-results.md) distinguish
recorded motion from ensemble uncertainty and sampling convergence.

![Registered window, size and sampler comparisons](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-precision-diagnostics.png)
<!-- copper-precision-results:end -->

![Copper shear responses and volume assignments under two stress conventions](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/copper-ensemble-paths.png)

The same loaded states give different volume assignments under Cauchy and
second Piola stress. These are results for two identified copper models;
the [study guide](docs/copper-ensemble.md) gives the states, parent intervals
and limitations.

## Installation choices

The reference engine needs **Python 3.10 or newer** and the standard library.
From a checkout:

```sh
python3 -m matterweave chain --steps 10
```

For an installed command, use an active Python environment:

```sh
python3 -m pip install .
matterweave chain --steps 10
```

Install the optional array backend for checkpoints, staged protocols, NVT,
NPT and FFT electrostatics:

```sh
python3 -m pip install '.[arrays]'
```

[Installation details](docs/installation.md) cover minimal, optional and
offline environments. Simulation commands never install dependencies.

## Run your own simulation

A [JSON run file](docs/run-files.md) specifies the initial state, explicit
interaction coefficients, cell, integration settings and optional stages.
For example, with the arrays extra installed:

```sh
python3 -m matterweave --input examples/activation_schedule.json \
  --backend numpy --pressure --checkpoint /tmp/matterweave-phase.npz
python3 -m matterweave --resume /tmp/matterweave-phase.npz --steps 3 --pressure
```

Checkpoints embed model parameters and the physical integration phase.
Use a fresh trajectory path when adding `--dump`; writers create output
files exclusively. [Restart conventions](docs/reference.md) describe the
saved state and supported continuation paths.

## Run a bundled example

The standard-library Python API can also compose a small system directly:

```python
from matterweave import Cell, LennardJones, State, velocity_verlet

state = State((0, 1), (1., 1.), ((0., 0., 0.), (1.2, 0., 0.)),
              ((0., 0., 0.),) * 2, Cell((8., 8., 8.)))
for state, observation in velocity_verlet(state, [LennardJones()], .002, 10):
    print(state.step, observation.energy)
```

The [API reference](docs/reference.md) and [feature catalog](docs/features.md)
cover the available interactions, analysis functions, controls and formats.
The [free-energy workflow guide](docs/free-energy-workflows.md) connects
soft-core models, activation schedules, perturbations, estimators and MBAR files.

## Run a larger periodic fluid

| Execution path | Intended use |
| --- | --- |
| Python reference | Explicit native physics, validation and custom compositions |
| NumPy CPU | Array dynamics, optimized ordinary LJ, optional NumPy EAM, selected molecular kernels, baths and checkpoints |
| MPI | The documented distributed-fluid subset; see [MPI scope](docs/mpi.md) |

Advanced interactions can retain reference kernels inside NumPy dynamics.
The [optional NumPy EAM path](docs/eam-numpy.md) accelerates one direct native
EAM term with explicit geometry and composition bounds.
Their practical size and speed depend on the model, geometry and requested
observations. Ordinary LJ throughput is not a promise for every force field.
[Measured reference-kernel costs](docs/reference-performance.md) explain
soft-core execution and its numerical range safeguards.

## Comparison with LAMMPS

The optional [local workbench](docs/workbench.md) provides an orbitable
particle view, recorded playback, measurements, run controls and scientific
comparison tables. The browser is the only GUI: its Analysis page provides
replica and paired comparisons, thermal diagnostics, curvature plots and
scientific/movie exports.

The frontend now uses React, Next.js and TypeScript. From the GUI checkout,
`make install`, `make build`, then `make up` install and launch it. Browser
clients and installed Python packages use the prebuilt interface without Node.

![Browser workbench with recorded copper playback and measurements](docs/browser-workbench/copper.png)

This interface screenshot shows the completed 864-atom, 600-K source precision
branch at recorded frame index 240 and 1200 ps elapsed. The statistical results and
full recorded movies are linked above.

[![Current browser workflow: simulation, playback, builder and analysis](docs/browser-workbench/walkthrough.gif)](docs/browser-workbench/walkthrough.mp4)

[Browser walkthrough (MP4)](docs/browser-workbench/walkthrough.mp4): a real
1,500-step model-fluid run, recorded playback, model building and the saved
copper analysis. This screen recording demonstrates the interface; the
scientific coordinate movies above retain their original source records.

![Current browser analysis of recorded copper curvature](docs/browser-workbench/curvature.png)

Correctness checks include independent analytic results, energy/force and
cell derivatives, matched reference trajectories and checkpoint continuation.
Feature guides state units, parameter conventions and supported combinations.
They retain raw differences when numerical conventions intentionally differ.

[Reference comparisons](docs/lammps-comparison.md) and the detailed
[feature catalog](docs/features.md) link the saved benchmark evidence.
Small-system agreement establishes those controls; it does not establish
performance or equilibrium properties for arbitrary systems.

## MPI agreement and energy conservation

[MPI verification and scaling](docs/mpi.md) describe the tested distributed
subset. [Integration checks](docs/lammps-comparison.md) include energy drift
and timestep refinement. Reproduce measurements on the intended hardware
before choosing a production system size.

## Working with the engine

Run the regression suite from the package root:

```sh
python3 -m unittest discover -s tests
```

The source distribution includes tests, internal fixtures, examples, guides
and benchmark programs. Large generated benchmark records and external
LAMMPS data/potential files remain separate checkout resources. The local
package driver checks source and installed-wheel tests; recorded validation
covers Python 3.10 and 3.14, both with and without the arrays extra.

The [feature catalog](docs/features.md) preserves the previous detailed
README content. [Native coverage](docs/native-coverage.md) defines current
capabilities and remaining boundaries.
