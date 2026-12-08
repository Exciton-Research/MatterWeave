# MatterWeave documentation

Start with the [user guide](user-guide.md) for an end-to-end calculation,
or the [stretched-bond tutorial](first-simulation.md) for a minimal example
with an analytic solution. The guides below organize the existing detailed
documentation by task.

The [documentation map](documentation-map.md) groups the manuals into fourteen
categories, including [architecture](architecture.md),
[troubleshooting](troubleshooting.md), and [contribution guidance](contributing.md).

The [four-family physics demonstrations](package-physics.md) add 68 fresh
cases of interacting-fluid structure, polymer memory, granular restitution
and nonlinear field alignment, with measured-data figures and complete traces.

The [277-configuration system campaign](system-campaign.md) records broad
short-run execution, Python/NumPy observations and checkpoint continuation,
including the original failures and their repairs.

The [visual gallery](gallery.md) brings together recorded simulation videos,
animated previews and figures from the copper and fluid studies.
The completed [aluminium, polymer and water studies](system-expansion-results.md)
add physical observations, sampling diagnostics and six more WebGL movies.
The [fresh-material follow-up](materials-campaign-results.md) adds argon-scaled
fluid, silicon and molten salt, with refined thermal water, fresh longer
polymer sampling, external references and five new recorded movies.

The [fixed precision and refined-salt follow-up](materials-followup-results.md)
adds 80 fresh native trajectories, sixteen salt thermal continuations and
32 long source controls with four seed groups per state. Its [methods](materials-followup.md),
[article](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/materials-followup.pdf) and
[four recorded movies](media/materials-followup/README.md) retain all outcomes.

The [focused molten-NaCl author-review package](paper-submission.md) adds
a physical manuscript, supporting information, all retrospective windows,
a cover letter and portable sources. Required author metadata and approvals
remain separate from its technical checks.

## Start and run

- [Installation and optional dependencies](installation.md)
- [User guide](user-guide.md)
- [Browser workbench and scientific analysis](workbench.md)
- [First simulation and timestep refinement](first-simulation.md)
- [JSON run files](run-files.md)
- [Python API, units and numerical conventions](reference.md)
- [Generated model parameters](api-parameters.md)
- [NumPy dynamics and checkpoints](large-systems.md)
- [Distributed-fluid scope](mpi.md)

## Models and scientific workflows

- [Physical systems studied, conditions and evidence](studied-systems.md)
- [Fixed precision and refined-salt methods](materials-followup.md)
- [Complete fresh precision, bath and salt source-control results](materials-followup-results.md)
- [Fresh-material methods, physical references and sampling design](materials-campaign.md)
- [Argon, silicon, molten NaCl, refined water and fresh polymer results](materials-campaign-results.md)
- [Additional-system methods: aluminium, short-chain melts and water](system-expansion.md)
- [Completed temperature responses, numerical controls and videos](system-expansion-results.md)

- [Supported combinations and limitations](native-coverage.md)
- [Model and backend support matrix](support-matrix.md)
- [Detailed feature catalog](features.md)
- [Molecular and material imports](system-import.md)
- [Typed pair compositions](radial-mixtures.md)
- [Periodic images and exclusions](periodic-images.md)
- [Electrostatics and mesh methods](mesh-electrostatics.md)
- [Rotating spheres](sphere-contacts.md) and [ellipsoids](ellipsoids.md)
- [Free-energy workflows](free-energy-workflows.md)
- [NumPy soft-core LJ and checkpoint behavior](softcore-numpy.md)
- [NumPy EAM and conserved-momentum temperature controls](eam-numpy.md)
- [Sampled harmonic free energy and replica uncertainty](scientific-example.md)
- [Interacting-fluid free energy, overlap and local structure](fluid-free-energy.md)
- [Fresh-seed confirmation, particle count and independent analysis](fluid-confirmation.md)
- [Longer thermal controls and original-run continuation](thermal-followup.md)
- [Paired refinement of remaining overlap bottlenecks](bridge-refinement.md)
- [Static copper elasticity and experimental context](copper-elasticity.md)
- [Finite-temperature copper expansion and isothermal response](copper-temperature.md)
- [Copper temperature--volume response, results and reproduction](copper-confirmation.md)
- [Copper convergence, reverse paths and prestress](copper-path.md)
- [Stress conventions and independent shear response](copper-response.md)
- [Fresh common-window copper confirmation and cutoff-aware curvature](copper-ensemble.md)
- [Diagnostic copper sampling, timestep and strain controls](copper-sampling.md)
- [Independent copper precision confirmation and balanced-size design](copper-precision.md)
- [Native/source warm-state precision companion](copper-native-precision.md)
- [Cubic symmetry and the density-curvature channel](copper-density-response.md)
- [Stress observables and thermal fractions in the precision study](copper-precision-stress.md)
- [Publishing and independently checking precision evidence](copper-precision-evidence.md)
- [Precision figures, manuscripts and recorded movies](copper-precision-reporting.md)
- [MBAR conventions](multistate.md) and [MBAR files](mbar-files.md)

## Files and interoperability

- [State and coefficient imports](system-import.md)
- [LAMMPS data](general-data.md) and [custom dumps](general-dump.md)
- [XYZ output](xyz-export.md), [extended XYZ](extxyz-export.md), [DCD](dcd.md)
- [YAML output](yaml-export.md) and [binary trajectories](binary-dump.md)

## Validation and methods

- [Development and documentation checks](development.md)
- [Release preparation](releasing.md)
- [Validation and reproducible results](validation.md)
- [Reference comparisons](lammps-comparison.md)
- [Reference-kernel costs](reference-performance.md)
- [Longer timings and separate pressure/output costs](reference-benchmarks.md)
- [Interleaved NumPy soft-core timings and larger-system controls](softcore-benchmarks.md)
- [Conservative dynamics and engine checks](engine-validation.md)
- [Custom potentials](custom-potential.md) and [custom integration](custom-integrator.md)
- [Research manuscript and evidence map](https://github.com/Exciton-Research/matterweave-micro-repo/blob/main/papers/README.md)

## Working with MatterWeave in Python

[Install only the features you need](installation.md): the reference engine
uses the standard library; NumPy, MPI and the browser workbench are optional.

MatterWeave keeps the simulation state, force models, and integration code
accessible from Python. This is useful when your workflow needs custom
physics, repeated simulation runs, or direct access to the numerical method.

## Define your own physics

Write a position-dependent potential with `evaluate(state)` on the serial
engine, or supply NumPy force functions through `extra_potentials` on the
single-node array engine. Combine these terms with built-in pair, bond,
angle, and dihedral forces. Custom terms can report virials for pressure
measurements and NPT dynamics. [Custom potentials](custom-potential.md)

Custom integration hooks let you update positions and velocities around the
engine's force evaluation while reusing its interactions, neighbor lists,
pressure reporting, and checkpoint storage. Supply evolving algorithm state
explicitly to preserve it across restarts. The current interface supports
fixed periodic cells and one force evaluation per step through the NumPy
Python API. [Custom integrators](custom-integrator.md)

## Connect simulation and analysis

Call a simulation from a Python script or notebook and consume its frame
iterator. The array engine returns NumPy positions, velocities, and forces,
so analysis can run as each frame arrives. Parameter sweeps and external
optimizers can call the same API repeatedly. MatterWeave includes energy
minimization; fitting objectives and external optimizer adapters are supplied
by the user. [Public API](reference.md) and [array simulations](large-systems.md)

## Inspect and modify numerical methods

Force laws and integration steps are Python functions that can be read,
debugged, and modified directly. The serial engine uses the standard library.
The array engine adds NumPy, whose compiled operations accelerate bulk
calculations. Python-level loops and callback overhead still affect
performance. The measured LAMMPS comparisons help assess accuracy and
throughput for the systems tested. [Comparison results](lammps-comparison.md)

## Start a simulation

The run-file guide covers built-in interactions, minimization, Langevin
thermostats, NPT temperature and pressure ramps, trajectory output, and restart. Python functions for custom
forces and custom integrators are supplied directly through the Python API.
[Run files](run-files.md) and [first simulation](first-simulation.md)

- [Completed copper precision results](copper-precision-results.md)
