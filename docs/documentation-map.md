# Documentation map

Use this map to choose a guide for installation, model selection, execution, analysis or development. The detailed model guides describe supported numerical combinations.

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
| Release and packaging | [releasing](releasing.md) | Distribution builds, installed-package validation and release inventories |

## Workbench documentation

The separate workbench also provides focused guides for input building, worked examples and scientific analysis.

- [workbench](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/workbench.md)
- [system-builder](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/system-builder.md)
- [builder-examples](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/builder-examples.md)
- [analysis](https://github.com/Exciton-Research/MatterWeave-GUI/blob/main/docs/analysis.md)

## Choosing models and validating runs

The architecture, troubleshooting and contribution guides address questions that span multiple models. Use each model guide together with the backend support matrix and its validation record when choosing a calculation.

The [release guide](releasing.md) describes distribution builds, installed-package validation, release inventories and package metadata.
