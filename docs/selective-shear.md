# Selective shear pressure control

`TriclinicNPT(..., shear_axes=('xy',))` activates the xy shear generator
along with the three independent normal pistons. `StressNPT` accepts the
same option. Any distinct subset of `xy`, `xz`, `yz` is accepted, including
an empty tuple; the default activates all three, preserving existing runs.
Run files use `"shear_axes":["xy"]` inside `"mode":"tri"` or `"stress"`.

Each active piston has mass `(N+1)*T_initial*pdamp^2`. Inactive shear rates
are exactly zero; saved nonzero inactive rates are rejected. The piston
thermostat controls `3+len(shear_axes)` degrees of freedom, including its
chain forces and extended-energy coordinate contribution. Particle baths,
MTK, ramps and reference-cell stress work retain their existing definitions.

The selection constrains generators of cell motion, with `h_dot=G*h`.
It does not fix the numerical values of omitted raw tilt entries. Normal
advection and the product of xy and yz motion can change an inactive xz
entry. This retains affine motion and the conservative pressure work of
the existing symmetric integrator. LAMMPS `fix npt` instead skips inactive
tilt updates and offers separate tilt-scaling flags. Initial zero tilts
give useful comparisons, but these conventions differ for general tilted cells.

Points, rotating spheres and ellipsoids support the selected generators.
Checkpoints preserve the selection and all thermostat state, with exact
continuation from both initial and intermediate frames. Fully periodic
cells remain required. Selected normal axes and dilation groups are
separate controls.

The [benchmark](../benchmarks/selective_shear.py) checks every subset under
hydrostatic and reference-cell stress loading at two timesteps, with
three-element thermostat chains. All 32 runs continue exactly. Same-state
forces, energies and pressure agree with serial LAMMPS; trajectory
differences shrink under timestep refinement. An independent ideal-gas
calculation verifies selected initial shear acceleration and zero inactive
generator rates. Tests also verify affine advection, extended-energy
convergence and finite-particle restart.
[Measurements and reproduction](../benchmarks/results/selective-shear/README.md).

The consulted source is
[`fix_nh.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp)
and its [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst),
revision `06428256f980b63d014d81b9ad973a6141976a1b`. The active piston count
follows `nhc_press_integrate`; cell-motion differences follow `remap`.
