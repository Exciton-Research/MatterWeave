# MatterWeave user guide

MatterWeave runs classical particle simulations from Python or a JSON run
file. You specify particles, interactions, boundaries and a numerical method;
the engine returns completed states and physical observations. It supports
atoms, coarse-grained particles, rotating spheres and rigid bodies through
explicit model combinations.

This guide takes you from installation to a reproducible calculation. The
[documentation index](README.md) connects the detailed feature guides. Check
[native coverage](native-coverage.md) for the combinations supported by a
particular model.

## 1. Install an execution path

The reference engine needs Python 3.10 or newer and the standard library.
From the repository root, this command works without installing extras:

```sh
python3 -m matterweave chain --steps 10
```

For an installed command, create and activate a Python environment, then
install the local package:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
matterweave chain --steps 10
```

On Windows, activate with `.venv\Scripts\activate` instead. Add NumPy for
array dynamics, checkpoints, staged protocols, NVT and NPT:

```sh
python -m pip install '.[arrays]'
```

| Path | Choose it for | Requirements and boundaries |
| --- | --- | --- |
| Python reference | Small systems, explicit model composition, custom forces and numerical checks | Standard library; model-specific bounds apply |
| NumPy CPU | Array dynamics, checkpoints, temperature/pressure control and optimized ordinary LJ | NumPy >= 1.24; many advanced forces still use reference kernels |
| MPI | The distributed periodic LJ-fluid subset | NumPy, mpi4py and a matching MPI installation; fixed orthorhombic cells and documented pair models |

The [installation guide](installation.md) covers offline environments and
source archives. Simulation commands never install dependencies automatically.

## 2. Understand a calculation

Four objects organize the Python reference interface:

| Object | Meaning |
| --- | --- |
| `State` | IDs, masses, positions, velocities and optional particle properties at a completed step |
| `Cell` | Box lengths, triclinic tilts and independently periodic lattice directions |
| Potential sequence | Explicit interactions or controls evaluated together |
| `Evaluation` | Energy, forces and optional virial, torques, charges or contact history |

Particle IDs identify topology and selections. Storage indices identify rows
in the current arrays or tuples. They are different: a bond can connect IDs
10 and 20 even when those particles occupy rows 0 and 1. Reference `State`
objects are immutable; use `dataclasses.replace` to construct changed states.

Positions are unwrapped Cartesian coordinates. A periodic cell changes
displacements used in the force calculation; it does not require you to wrap
saved positions. In a restricted triclinic cell the lattice vectors are
`(lx,0,0)`, `(xy,ly,0)` and `(xz,yz,lz)`.

MatterWeave does not convert physical units automatically. Choose consistent
mass, length, energy and time units for every coefficient. Reduced LJ units
often set mass, sigma, epsilon and the Boltzmann constant to one. Imported
parameter files retain their documented units. See the
[API and numerical conventions](reference.md) before combining force fields.

## 3. Run a small system in Python

This example stretches a harmonic bond between two particles at rest:

```python
from matterweave import HarmonicBonds, State, evaluate, velocity_verlet

initial = State(
    ids=(10, 20), masses=(1.0, 1.0),
    positions=((0.0, 0.0, 0.0), (1.2, 0.0, 0.0)),
    velocities=((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
)
terms = (HarmonicBonds(bonds=((10, 20),), stiffness=2.0, length=1.0),)
assert evaluate(initial, terms).forces[0][0] > 0

for state, observation in velocity_verlet(initial, terms, dt=0.01, steps=100):
    if state.step % 25 == 0:
        separation = state.displacement(1, 0)[0]
        total_energy = observation.energy + state.kinetic_energy
        print(state.step, separation, total_energy)
```

The iterator includes step zero and each complete integration step. Initial
separation is 1.2 and total energy is 0.04. At time one, separation is about
0.91677. The [first-simulation tutorial](first-simulation.md) derives the
analytic oscillator solution and explains timestep refinement.

Consume the iterator as it runs to stream analysis. Calling `list(...)`
retains every frame and is useful for short checks; it can use substantial
memory for long trajectories.

## 4. Describe a periodic system in JSON

Save the following as `pair.json` in your working directory. It is a minimal
periodic two-particle example, not an equilibrated bulk-fluid sample.

```json
{
  "version": 1,
  "positions": [[1.0, 1.0, 1.0], [2.2, 1.0, 1.0]],
  "velocities": [[0.0, 0.03, 0.0], [0.0, -0.03, 0.0]],
  "masses": [1.0, 1.0],
  "box": [8.0, 8.0, 8.0],
  "potentials": {
    "lennard_jones": {
      "epsilon": 1.0, "sigma": 1.0,
      "cutoff": 2.5, "skin": 0.3,
      "cutoff_mode": "force_shift"
    }
  },
  "dt": 0.002,
  "steps": 20
}
```

With the arrays extra installed, run:

```sh
python -m matterweave --input pair.json --backend numpy --pressure \
  --checkpoint pair-phase.npz > pair.csv
python -m matterweave --resume pair-phase.npz --steps 10 --pressure \
  > pair-resumed.csv
```

The first run ends at step 20. The resumed CSV starts with the saved step 20
and ends at step 30; keep one copy of that boundary row when joining logs.
Use a fresh working directory for these filenames. Trajectory writers create
their outputs exclusively. Checkpoints use an atomic replacement mechanism
so a failed save preserves the previous checkpoint.

The [run-file reference](run-files.md) explains particle imports, model lists,
minimization, baths, output and staged protocols. For a larger existing input,
try `examples/nvt-liquid.json` with `--backend numpy --temperature`.

## 5. Choose interactions and controls

Start with the smallest complete model needed for the scientific question.
Specify cross interactions, exclusions and long-range terms using each
feature's conventions; a shared particle type label does not infer a complete
force field.

| Task | Start here |
| --- | --- |
| Pair mixtures and molecular topology | [Reference](reference.md), [radial mixtures](radial-mixtures.md), [CHARMM](charmm.md) |
| Periodic electrostatics | [Supported combinations](native-coverage.md), [mesh electrostatics](mesh-electrostatics.md), [slabs](slab-electrostatics.md) |
| Metals and reactive models | [Native coverage](native-coverage.md), then the named model guide |
| Rotating particles and contacts | [Spheres](sphere-contacts.md), [ellipsoids](ellipsoids.md), [finite constraints](finite-constraints.md) |
| Relaxation and thermal control | [Run files](run-files.md), [Verlet controls](verlet-controls.md), [temperature scaling](temperature-scaling.md) |
| Custom methods | [Custom potentials](custom-potential.md), [custom integrators](custom-integrator.md) |

For ordinary minimum-image pair models, the cutoff must fit within half the
shortest periodic face height. Explicit [periodic image sums](periodic-images.md)
are a separate supported composition with enumeration bounds and self-image
conventions. Do not use a larger cutoff to silently change between these models.

NVE advances the specified equations without an imposed temperature bath.
NVT controls temperature at fixed volume; NPT also evolves the cell under
the chosen pressure control. Select one compatible bath/control combination
and read its ramp and degree-of-freedom rules. Constraints, rigid-body spin,
streaming motion and removed center-of-mass motion affect temperature
definitions. A temperature target alone does not demonstrate equilibration.

## 6. Read energy, pressure and trajectories

Reference evaluation energy is `observation.energy`. Array frames expose
`potential_energy`, `kinetic_energy`, optional `rotational_kinetic_energy`
and optional `extended_energy`. Extended energy is an ensemble-specific
diagnostic, not an output promised by every integrator or protocol.

For reference pressure, evaluate with a virial and use the same state's
velocities:

```python
from matterweave import Cell, LennardJones, State, evaluate, pressure_tensor

state = State((0, 1), (1.0, 1.0),
              ((1.0, 1.0, 1.0), (2.2, 1.0, 1.0)),
              ((0.0, 0.03, 0.0), (0.0, -0.03, 0.0)), Cell((8.0,) * 3))
observation = evaluate(state, (LennardJones(),), virial=True)
pressure = pressure_tensor(state, observation)
print(pressure.scalar, pressure.xx, pressure.xy)
```

Pressure components are ordered `xx, yy, zz, xy, xz, yz`; hydrostatic pressure
is one third of the trace and is positive in compression. Cauchy stress has
the opposite sign. Whole-cell pressure uses kinetic and interaction moments
divided by finite positive cell volume. See
[pressure and stress](reference.md#pressure-and-stress) for noncentral terms
and the distinction between physical and integration forces.

Use the [format guides](README.md#files-and-interoperability) for trajectory
exports and imports. Preserve particle IDs when tracking displacements or
combining data from different row orders.

## 7. Continue the physical simulation

With NumPy installed, checkpoints can also be used directly from Python:

```python
from matterweave.checkpoint import restart, save_checkpoint

last = None
for frame in restart("pair-phase.npz", steps=10, pressure=True):
    last = frame
save_checkpoint("pair-continued.npz", last)
assert last.step == 30
```

Checkpoints retain the supported model specification and integration phase,
including applicable random, thermostat, barostat, contact and protocol state.
The engine reconstructs neighbors on restart. Custom Python callbacks require
the matching hooks described in their guide.

Exact continuation is tested within a fixed numerical environment. Changing
Python, NumPy, hardware, worker count or reduction order can change rounding;
do not assume byte-identical trajectories across those changes. Keep the
original input, checkpoint, dependency versions and analysis script with the
scientific record. See [checkpoint conventions](large-systems.md).

## 8. Build a free-energy workflow

The [free-energy guide](free-energy-workflows.md) connects soft-core models,
activation schedules, energy perturbations, TI, BAR and MBAR. Activation
endpoints differ by model: zero Beutler activation disables its component,
whereas zero Gapsys activation restores the ordinary interaction.

An activation path changes the Hamiltonian in time and generally performs
external parameter work. Its mechanical energy need not be conserved.
Separate reciprocal terms and physical charges retain their explicit
settings unless you change them through the appropriate API.

For an analytic MBAR check, this two-state input has the exact reduced
free-energy difference 100:

```python
from matterweave import multistate_free_energy

result = multistate_free_energy(((0.0, 0.0), (1000.0, -800.0)), (1, 1))
assert result.reduced_free_energies == (0.0, 100.0)
print(result.residual)
```

Real calculations need pooled reduced potentials from the intended sampling
ensembles and correct sample counts. Numerical convergence is separate from
equilibration, correlation, overlap quality and statistical uncertainty.
The solver reports numerically unresolved overlap as an error. Read
[MBAR conventions](multistate.md) before interpreting a result.

## 9. Validate and size your calculation

Check a small configuration against an analytic result or an independent
implementation. Match coefficients, units, shifts, exclusions and boundary
conditions. Test forces against energy derivatives and pressure against
cell derivatives where applicable. Repeat trajectories at a smaller timestep
over the same physical duration.

The package regression command is:

```sh
python -m unittest discover -s tests
```

The [validation guide](validation.md) explains the different checks and the
saved evidence. Passing tests establish their tested controls, not every
combination or the accuracy of a force field for a material.

Measure your actual model before scaling up. NumPy includes optimized
ordinary LJ, but advanced models can still execute reference loops. In the
audited 512-particle controls, corrected soft-core LJ and CHARMM achieve
about 1.31 and 1.00 steps/s, respectively, while ordinary controls are much
faster. See [reference costs](reference-performance.md) and the separate
[ordinary-array measurements](large-systems.md). Short timings are diagnostic;
include neighbor rebuilds, requested output and representative production
duration in your own measurements.

## 10. Resolve common problems

| Symptom | Check |
| --- | --- |
| NumPy feature unavailable | Install the arrays extra in the same environment used to launch the command |
| Missing cross interaction | Supply the complete required type-pair table using the model's mixing rules |
| Cutoff or image-limit error | Check periodic face heights, explicit-image conventions and enumeration bounds |
| Existing trajectory path | Choose a fresh path; trajectory writers protect existing files |
| Nonfinite energy or force | Check overlaps, units, parameters and timestep on the smallest reproducing state |
| Temperature seems wrong | Check kinetic degrees of freedom, spin, constraints and streaming/drift removal |
| Restart differs | Compare numerical environments, worker count, saved phase and custom hooks |
| MBAR overlap/convergence error | Inspect the reduced matrix and sampling; increasing the iteration budget alone may not resolve it |

Continue with the [documentation index](README.md),
[complete API conventions](reference.md) or [feature catalog](features.md).
