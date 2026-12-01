# Model and backend support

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
