# Nonhydrostatic normal and shear loading

`StressNPT` adds independent nonhydrostatic normal and shear components
to the [six-component pressure integrator](triclinic-pressure.md). Its
`pressure` is the hydrostatic part; `deviatoric` contains
`[xx,yy,zz,xy,xz,yz]` and its three diagonal components must sum to zero.
Targets use the pressure convention, positive in compression. Negate a
Cauchy stress tensor expressed as positive in tension before supplying it.

```python
from matterweave import StressNPT

ensemble = StressNPT(temperature=.8, pressure=.05, tdamp=.3, pdamp=1.,
                    deviatoric=(.02,-.01,-.01,.003,-.002,.004),
                    tchain=3, pchain=3)
```

The reference-cell normal pressure targets at initialization are
`[.07,.04,.04]`, and the three shear targets are `[.003,-.002,.004]`.
All six cell components move independently. They share one pressure
damping time. Temperature, pressure and damping use the engine's existing
consistent units; temperature has Boltzmann's constant equal to one.

Use `"mode":"stress"` inside run-file `npt`. The
[64-particle example](../examples/stress-liquid.json) includes nonzero
shear loading and thermostat chains:

```sh
matterweave --input examples/stress-liquid.json --temperature --pressure \
  --extended-energy --dump stressed.dump --checkpoint stressed.npz > stressed.csv
matterweave --resume stressed.npz --steps 100 --temperature --pressure \
  --extended-energy > continued.csv
```

## Reference-cell work

Nonhydrostatic loading uses the reference-cell formulation in LAMMPS
`fix npt`, with its default `nreset=0`. It is not obtained by subtracting
six constant Cauchy targets from the instantaneous pressure tensor.
Let `h0` contain the reference lattice vectors as columns, `V0` be its
volume and `D` the supplied symmetric deviatoric pressure tensor. Define

```text
Sigma = V0 * inverse(h0) * D * inverse(h0).T
A(h)  = h * Sigma * h.T
Ustrain(h) = trace(A(h))/2
```

The normal piston drives are
`[V*(P_aa-P_hydro) + 2*K/(3*N) - A_aa]/W`; shear drives are
`[V*P_ab-A_ab]/W`, with `W=(N+1)*T_initial*pdamp^2`. At initialization
`A=V0*D`. During deformation the effective deviatoric target is `A/V`.
This distinction matters when the cell changes substantially.

`Ustrain` is the external strain-work potential. It is equivalently
`V0*trace(D*F.T*F)/2` with `F=h*inverse(h0)`. Its derivative with respect
to each of the six allowed cell strains is the corresponding component
of `A`. Constant-target extended energy adds this potential to the usual
physical, hydrostatic, piston and thermostat energies.

The native energy expression contracts matrices in the order required
by these piston forces. The consulted LAMMPS `compute_strain_energy`
instead contracts `Sigma` with `h*h.T`; these expressions differ for
tilted cells. Tests independently differentiate all six strain components
and verify second-order energy convergence. Dynamics use the same
time-symmetric shear splitting documented for `TriclinicNPT`, so reference
trajectories also differ at finite timestep and approach one another
as that timestep decreases.

## Reference resets, ramps and restart

For large deformations, set `reference_reset_steps` to a positive integer,
analogous to LAMMPS `nreset`. The cell at the start of every matching
step becomes the new reference, and `Sigma` is rebuilt. Step counts are
absolute engine steps; protocols use local stage steps, as for existing
ramps. Zero, the default, keeps the stage's initial reference throughout.

Resets change the external work potential, so `extended_energy` is
`None` when resets are enabled. Ramped temperature or hydrostatic pressure
also returns `None`, following existing NPT conventions. The deviatoric
tensor itself remains constant. `final_temperature`, `final_pressure`
and `ramp_steps` are supported; hydrostatic ramps shift all three normal
targets together.

Version 20 checkpoints retain the mode, eight thermostat/piston rates,
complete current cell, complete reference cell, all chain variables and
reset interval. The reference is never silently replaced by the current
cell on restart. Continuation is exact before and after reference resets,
within ramps and across protocol boundaries. Invalid or missing reference
state is rejected before overwriting an existing checkpoint.

The mode requires a fully periodic cell and uses native general-cell
force kernels. Native molecular, material and electrostatic terms are
supported. The origin stays fixed and the cell is not flipped to a
reduced representation. Fixed axes, partial coupling, independent damping
times, deviatoric target ramps, dilation groups and constrained NPT remain
separate extensions.

## Validation and references

The [benchmark](../benchmarks/stress_pressure.py) runs matched 64-particle
LAMMPS comparisons with nonzero values for every deviatoric component:
constant targets, timestep refinement, chains/substeps, ramps and reference
resets. It checks all cell components, trajectories, same-state forces,
energy and pressure, plus exact checkpoint continuation.
[Measurements and reproduction](../benchmarks/results/stress-pressure/README.md)

An independent ideal-gas calculation checks the entire initial strain
acceleration tensor. Tests cover the Green-strain work expression and
its six derivatives, second-order energy convergence, time reversal with
fixed targets/reference, equivalence to `TriclinicNPT` at zero deviatoric
stress, malformed state, CLI continuation and protocol transitions.

The [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
and [`fix_nh.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp),
especially `compute_sigma`, `compute_deviatoric`, `compute_strain_energy`
and `nh_omega_dot`, were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b`.
