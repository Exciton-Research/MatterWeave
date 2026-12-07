# Model and backend support

The [fixed precision and refined-salt follow-up](materials-followup-results.md)
adds fresh fluid, polymer and silicon sampling, actual refined salt thermal
continuations and independent long source-grid controls. Numerical agreement,
practical sampling intervals and experimental model accuracy remain distinct.

Choose the execution path for a calculation before choosing its size. The
NumPy interface also accepts reference models through adapters; accepting a
model does not imply a vectorized implementation. The table summarizes
tested families, not all possible combinations of the native registry.

| Family or operation | Standard library | NumPy dynamics | Distributed MPI | Evidence and restrictions |
|---|---|---|---|---|
| Ordinary LJ fluids and mixtures | Yes | Optimized pair paths | Selected LJ fluids | [MPI limits](mpi.md); [array tests](../tests/test_array_md.py) |
| Molecular bonded interactions | Yes | Native adapters and selected array paths | No general molecular backend | [Topology and units](reference.md); [bond tests](../tests/test_zero_bonded.py) |
| Soft-core and Gapsys pairs | Yes | Reference kernels through adapters | No | [Free-energy workflow](free-energy-workflows.md); [range controls](../tests/test_softcore_cell_work.py) |
| Uniform NumPy soft-core LJ | Requires NumPy | Explicit vectorized model with reference fallback | No | [Geometry, range and restart scope](softcore-numpy.md) |
| Direct Ewald electrostatics | Yes | Native adapters | No | [Electrostatics](mesh-electrostatics.md); charge, cell and exclusion rules are model specific |
| PPPM and mesh dipoles | Requires NumPy | Yes, selected compositions | No | [Mesh conventions](mesh-electrostatics.md), [dipoles](polar-mesh.md) |
| Tabulated EAM | Independent scalar evaluator | Optional explicit NumPy EAM path | No | [Geometry, single-term and restart limits](eam-numpy.md) |
| Metals, covalent and reactive models | Selected native models | Native adapters | No | [Feature catalog](native-coverage.md); each guide specifies parameterization and image limits |
| Spheres, bodies and contact history | Selected models and controls | Selected shape integrators | No | [Spheres](sphere-contacts.md), [bodies](ellipsoids.md), [constraints](finite-constraints.md) |
| Custom forces and integration | Reference force interface | Force callbacks and integration hooks | No general custom backend | [Forces](custom-potential.md), [integration](custom-integrator.md) |
| Pressure and cell control | Virial reporting | Selected NPT and cell controls | Selected fluid observations | Every composed force must supply the required cell work; [pressure](reference.md#pressure-and-stress) |
| Physical-phase checkpoints | Storage requires NumPy | Exact tested continuations | Separate distributed conventions | [Checkpoint scope](large-systems.md); checkpoint support is specific to model, shape and integrator |
| Free-energy analysis | FEP, BAR, TI and MBAR | Same analysis APIs | No collective estimator | [Estimator conventions](multistate.md); trajectory correlation requires separate uncertainty analysis |

The [constructor parameter reference](api-parameters.md) is generated from
all registered JSON styles. The [coverage catalog](native-coverage.md)
provides the detailed feature guides. Neither is a promise of complete
LAMMPS parity or arbitrary composition support. Consult the named guide and
run its validation controls when adding a new combination.

## Practical scope and scientific limits

The [studied-system guide](studied-systems.md) connects physical materials
and model choices with the retained scientific trajectories and references.

MatterWeave describes classical particle models: atoms, coarse-grained beads,
spheres and rigid bodies with explicit parameters. Selected charge and
polarization models add classical response variables; they do not solve an
electronic-structure or first-principles quantum problem. A coordinate file
does not determine a force field. Users must supply the interactions,
coefficients, topology, units and physical justification.

There are three separate boundaries when planning a calculation:

- **Implemented behavior:** consult the individual model guide for geometry,
  image sums, exclusions, integrators and continuation support. The registry
  does not certify every combination of its entries. Arbitrary LAMMPS input
  scripts and general automatic force-field assignment are outside the current
  interface.
- **Demonstrated execution:** optimized ordinary LJ, explicit NumPy soft-core
  LJ, optional NumPy EAM and reference adapters have different costs. The distributed backend is
  a fixed orthorhombic LJ-fluid/mixture subset, rather than a general molecular
  or reactive MPI engine. The recorded MPI measurements use one host; they
  do not establish cluster-network scaling. No general GPU production path
  is established by this support matrix.
- **Scientific evidence:** analytic checks, matched LAMMPS controls and exact
  continuation assess specific numerical behavior. They do not establish a
  parameter set's accuracy for a material, equilibration or sampling quality.
  New applications need their own timestep, cell-size, sampling and model
  checks, with uncertainty appropriate to the observable.

The current [fluid follow-up](fluid-confirmation.md) contains 192 trajectories
at three particle counts and one thermodynamic state point. It retains eight
large-system coarse-schedule independent-analysis mismatches. The observed
precision improvement depends on size and, for the largest system, the
correlation analysis. It establishes neither a universal sampling improvement
nor a bulk or material-specific free energy. The [validation guide](validation.md)
separates these scientific questions from package correctness tests.

The separate desktop currently adds local run control, scalar plots and
recorded particle-center playback with optional video export. Its center
rendering does not establish bond connectivity, body orientation, particle
size or a chemical mechanism. Consult the desktop README for its supported
trajectory formats and display limits.
