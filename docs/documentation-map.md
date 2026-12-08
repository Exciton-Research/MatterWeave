# Documentation map

Use this map to choose a guide for installation, model selection, execution, analysis or development. The software paper summarizes these categories and links to the manuals. The detailed model guides remain the authority for supported numerical combinations.

| Documentation type | Guides | Coverage |
| --- | --- | --- |
| Installation and environments | [installation](installation.md) | Core, optional dependencies and offline installation |
| Tutorials and user workflows | [user-guide](user-guide.md), [first-simulation](first-simulation.md), [run-files](run-files.md) | From an explicit input to a recorded calculation |
| Software architecture | [architecture](architecture.md) | State, evaluation, integration, observations and the separate workbench |
| Public API and conventions | [reference](reference.md), [api-parameters](api-parameters.md) | Constructor parameters, particle identity, units and numerical definitions |
| Models and backend scope | [features](features.md), [native-coverage](native-coverage.md), [support-matrix](support-matrix.md) | Interaction families, geometry restrictions and execution limits |
| Files and interoperability | [system-import](system-import.md), [general-data](general-data.md), [general-dump](general-dump.md), [coordinate-formats](coordinate-formats.md) | Coordinates, topology, parameters and supported conversions |
| Protocols and continuation | [run-files](run-files.md), [large-systems](large-systems.md), [system-campaign](system-campaign.md) | Staged calculations, checkpoint phase and tested restarts |
| Numerical validation | [validation](validation.md), [engine-validation](engine-validation.md), [lammps-comparison](lammps-comparison.md), [system-campaign](system-campaign.md) | Analytic, derivative, external-reference and continuation evidence |
| Physics studies and evidence | [studied-systems](studied-systems.md), [package-physics](package-physics.md) | Measured physical observables, intervals, conditions and retained limitations |
| Performance and parallel execution | [reference-performance](reference-performance.md), [reference-benchmarks](reference-benchmarks.md), [large-systems](large-systems.md), [mpi](mpi.md) | Model-specific cost and documented CPU and MPI scope |
| Workbench and analysis | [workbench](workbench.md) | Local server, builder, recorded playback, analysis and export |
| Extension and development | [custom-potential](custom-potential.md), [custom-integrator](custom-integrator.md), [development](development.md), [contributing](contributing.md) | Add models and integration hooks and validate them locally |
| Troubleshooting | [troubleshooting](troubleshooting.md) | Dependencies, backend choices, imported files, restart and rendering problems |
| Release and citation preparation | [releasing](releasing.md) | Release workflow is documented; license and author metadata remain unconfirmed |

## Workbench documentation

The separate workbench also provides focused guides for input building, worked examples and scientific analysis.

- [workbench](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/workbench.md)
- [system-builder](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/system-builder.md)
- [builder-examples](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/builder-examples.md)
- [analysis](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/analysis.md)

## Coverage and remaining decisions

The architecture, troubleshooting and contribution guides provide entry points for cross-cutting questions. Individual features still require their named guides and validation records. A documentation category being present is not a guarantee that every parameter combination has been documented or tested.

The release process is documented, while license, citation authors, release tag and archival DOI decisions remain pending. See [release preparation](releasing.md).
