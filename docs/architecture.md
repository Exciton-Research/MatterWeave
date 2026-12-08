# Software architecture

MatterWeave separates explicit particle state, model evaluation, integration,
recorded observations and continuation. The core engine and browser workbench
are separate Python packages. The [backend matrix](support-matrix.md) identifies
the model combinations supported by each execution path.

## State and model evaluation

`State` records particle IDs, masses, coordinates, velocities and optional
properties such as types, charges, radii or body orientations. `Cell` specifies
geometry and periodic directions. Reference states are immutable. IDs identify
particles in topology and selections; array indices identify stored rows.

A potential evaluates a state and returns an `Evaluation` containing energy,
forces and applicable quantities such as virial, torques or contact history.
Composition adds explicit terms under their documented conventions. A model
does not supply a force field merely because coordinates can be imported.
The [API reference](reference.md) and [custom-potential guide](custom-potential.md)
describe this interface.

## Integration and execution paths

The reference engine advances small calculations using the standard library.
The NumPy engine exposes array frames, selected optimized kernels, ensemble
controls and checkpoint workflows. Some models use scalar reference arithmetic
inside array integration, so array integration does not guarantee a vectorized
force implementation. The MPI implementation has its own restricted fluid
scope. [Array execution](large-systems.md), [MPI scope](mpi.md), and
[custom integration](custom-integrator.md) describe the boundaries.

The public CLI reads a versioned JSON run file and selects the appropriate
backend. A protocol can combine stages while retaining their integration
state. The [run-file guide](run-files.md) describes explicit parameters,
imported sources and output options.

## Observations and continuation

Completed frames provide physical observations and particle arrays to analysis
and writers. Trajectory output records selected frames. A checkpoint preserves
the applicable model and integration phase, which can include bath variables,
random streams, protocol clocks, orientation or contact memory. It serves a
different purpose from a coordinate-only file.

Exact-continuation evidence applies to supported models in the tested numerical
environment. The [277-configuration campaign](system-campaign.md) records a
broad continuation check, while the [physics studies](package-physics.md)
measure physical observables over specified windows.

## Browser workbench

The separate workbench serves exported frontend assets from Python and launches
the installed engine in a separate process. It connects saved inputs,
measurements, trajectories and available checkpoints. Playback reads recorded
coordinates. Node is needed to rebuild the frontend, rather than to run the
prebuilt Python application. The [workbench guide](workbench.md) describes
launching, run control, playback and analysis.
