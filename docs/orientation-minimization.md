# Relaxing rigid-body positions and orientations

The fixed-cell minimizer relaxes ellipsoid/quaternion states using both
center forces and body torques. This includes Gay-Berne interactions,
permanent dipoles and conservative compositions. Use ordinary `minimize`,
a run-file `minimize` block, or a protocol minimization stage with the
existing `semiaxes` and `quaternions` fields.

```python
result = minimize(state, potentials,
                  MinimizationSettings(ftol=1e-7, dmax=.1,
                                       amax=.1, rotation_scale=1.))
```

`amax` limits each body's angular trial displacement in radians; `dmax`
retains its Cartesian component limit. `rotation_scale` is a positive
length converting rotation to generalized coordinates: the gradient
contains forces and `torque/rotation_scale`, and `force_norm`/`ftol` use
their combined Euclidean norm. Point-particle searches retain their
original norm and operation order.

Scaled nonlinear conjugate directions use periodic resets and monotone
backtracking. Rotational trials use laboratory-axis quaternion exponentials
and normalize orientations. Invalid trials shorten the step. Velocities,
laboratory angular momenta, cell, identity, masses, shapes and MD step are
preserved. Only potential energy is minimized; the preserved kinetic state
is not part of the objective. Variational charges are updated normally.

A free body returns immediately with zero gradient. Stationarity does not
guarantee a global minimum. Constraints, velocity-dependent contacts and
hard reflections retain their restrictions. Budget limits or stalled line
searches return the last accepted configuration.

[Validation](../benchmarks/results/orientation-minimization/README.md)
recovers nine analytic uniform-field dipole minima across three scales and
three field directions. Source LAMMPS energies/forces/torques are checked at
the relaxed states; ordinary source Cartesian CG is not represented as
quaternion relaxation. Tests additionally cover simultaneous bond/orientation
relaxation, step bounds, state invariants and continuation of a minimization/MD
protocol after deleting its input.

References consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`:
`doc/src/min_style.rst` (Polak-Ribiere CG), `minimize.rst`, `src/min.cpp`,
`src/ASPHERE/pair_gayberne.cpp` (orientation torque), and native rigid-rotor
quaternion conventions. Orientation relaxation is a native extension.
