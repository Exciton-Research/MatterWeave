# MatterWeave

MatterWeave is a Python engine for classical particle simulation. Define
particles, interactions and boundary conditions, run a calculation, and
analyze its energies, forces, trajectories and other observables. Models
include atoms, coarse-grained beads, rotating spheres and rigid bodies.

Use Python to compose models and custom forces, or describe a calculation
in a JSON run file. The reference engine uses the Python standard library.
Optional NumPy execution provides array dynamics, temperature and pressure
controls, and checkpoints. MPI supports a documented fluid subset.

[User guide](docs/user-guide.md) · [Documentation](docs/README.md) ·
[Model and backend support](docs/support-matrix.md) ·
[Python API](docs/reference.md)

## Install

From a source checkout, use Python 3.10 or newer:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
matterweave chain --steps 10
```

On Windows, activate with `.venv\Scripts\activate`.
Add the arrays extra for NumPy dynamics, checkpoints, staged protocols, NVT,
NPT and FFT electrostatics:

```sh
python -m pip install '.[arrays]'
```

The [installation guide](docs/installation.md) covers optional dependencies,
MPI, offline installation and source archives.

## Define a system in Python

```python
from matterweave import Cell, LennardJones, State, velocity_verlet

state = State(
    ids=(0, 1), masses=(1.0, 1.0),
    positions=((0.0, 0.0, 0.0), (1.2, 0.0, 0.0)),
    velocities=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    cell=Cell((8.0, 8.0, 8.0)),
)
for state, observation in velocity_verlet(state, [LennardJones()], 0.002, 10):
    print(state.step, observation.energy)
```

This two-particle example uses reduced units. `observation.energy` is the
potential energy; add `state.kinetic_energy` for the total energy.
The [first-simulation tutorial](docs/first-simulation.md) provides an analytic
bonded example, and the [user guide](docs/user-guide.md) explains particle
identity, periodic cells, units and model composition.

## Run an input file and resume it

A [JSON run file](docs/run-files.md) specifies the initial particles,
interaction coefficients, cell, integration settings and optional stages.
With the arrays extra installed, run this bundled example from the engine checkout:

```sh
python -m matterweave --input examples/activation_schedule.json \
  --backend numpy --pressure --checkpoint phase.npz
python -m matterweave --resume phase.npz --steps 3 --pressure
```

Use a new checkpoint filename for each calculation. Checkpoints store model
parameters and the supported integration phase, including applicable bath,
random-stream and protocol state. Coordinate files serve a different purpose;
see [checkpoint conventions](docs/large-systems.md).

## Choose models and an execution path

| Path | Intended use | Scope |
| --- | --- | --- |
| Python reference | Small systems, model composition and custom interactions | Standard library; model-specific restrictions apply |
| NumPy CPU | Array dynamics, ensemble controls and checkpoints | Selected optimized kernels; other models use reference arithmetic |
| MPI | Distributed periodic fluids | The pair models, cells and controls listed in the [MPI guide](docs/mpi.md) |

The [feature catalog](docs/features.md) lists interactions, integration
methods, analysis routines and file formats. The
[backend matrix](docs/support-matrix.md) and model guides describe supported
combinations. Performance depends on the model, geometry and requested output;
see [measured kernel costs](docs/reference-performance.md).

Supply explicit parameters and consistent units. Importing coordinates does
not assign a force field. [Structure imports](docs/system-import.md) and
[free-energy workflows](docs/free-energy-workflows.md) describe those tasks.

## Use the browser workbench

The separate [MatterWeave workbench](https://github.com/Exciton-Research/MatterWeave-GUI)
provides input building, run control, particle playback, measurement plots and
analysis of saved results. Its Python package serves the bundled browser
interface. See the [workbench guide](docs/workbench.md) for installation and use.

[![Browser workbench: simulation, playback, builder and analysis](docs/browser-workbench/walkthrough.gif)](docs/browser-workbench/walkthrough.mp4)

The walkthrough shows a model-fluid run and saved copper results. The
[gallery](docs/gallery.md) contains simulation videos and scientific figures;
the [studied-system guide](docs/studied-systems.md) records their models,
conditions, observations and sampling limits.

## Validation and development

[Validation](docs/validation.md) includes analytic checks, force and cell
derivatives, matched LAMMPS calculations and checkpoint continuation.
The [configuration campaign](docs/system-campaign.md) covers 277 bundled
inputs, and the [physics studies](docs/package-physics.md) report measured
observables for fluid, polymer, granular and dipolar models. Each record
states its conditions and limitations; numerical agreement alone does not
establish equilibrium or material accuracy.

Run the local regression suite from the engine checkout:

```sh
python -m unittest discover -s tests
```

See [contributing](docs/contributing.md), [development checks](docs/development.md)
and [architecture](docs/architecture.md) for extending the package. Examples
of [custom potentials](docs/custom-potential.md) and
[custom integration](docs/custom-integrator.md) document the extension APIs.
