# Pressure control over lengths and shear

`TriclinicNPT` controls the three lengths and three tilts of a fully
periodic cell independently. The external normal pressure is a common
scalar; all three external shear stresses are zero. This implements the
equations selected by LAMMPS `fix npt tri`, including MTK corrections,
thermostat chains, substeps and optional temperature/pressure ramps.

```python
from matterweave import Cell, TriclinicNPT
from matterweave.array_md import periodic_md

cell = Cell([8., 8., 8.], tilts=[.4, -.2, .3])
ensemble = TriclinicNPT(temperature=1., pressure=.1, tdamp=.2, pdamp=1.,
                       tchain=3, pchain=3)
frames = periodic_md(positions, velocities, cell, npt=ensemble, steps=1000)
```

In a run file, use `"mode":"tri"` inside `npt`. Optional top-level
`tilts` specify `[xy,xz,yz]`; an initially orthorhombic box is also accepted.
The cell origin stays zero. Units, absolute-step ramps and chain settings
follow [independent-axis NPT](anisotropic-pressure.md).

## Equations and integration

All six piston masses are `W=(N+1)*T_initial*pdamp^2`. Diagonal piston
accelerations are `[V*(P_aa-P_target)+2*K/(3*N)]/W`; shear accelerations
are `V*P_ab/W`. The piston thermostat controls six kinetic degrees of
freedom with first mass `T_initial*pdamp^2`. Particle temperature uses
`3*N` velocity degrees of freedom.

Writing the restricted cell as an upper triangular matrix `h`, with
lattice vectors as columns, cell motion obeys `h_dot = G*h`. The upper
triangle of `G` contains the six piston rates. Particle velocity evolution
contains `-G*v` and the usual MTK trace correction. Fractional positions
are retained during each cell remap; Cartesian drift occurs between two
half-step remaps. Cell, velocities and forces all use the current shape.

The native splitting is symmetric in time. It intentionally differs
from `FixNH::remap` and `nh_v_press` in the consulted LAMMPS source:

- The second shear half-step uses the updated diagonal cell lengths.
  LAMMPS reads the previous `h[1]` and `h[2]` until `set_global_box`.
- Velocity shear is split symmetrically around the yz update, retaining
  the xy/yz cross term. A forward xy update followed by yz alone omits it.

Consequently trajectories differ at finite timestep, while same-state
forces, energies and pressures agree to roundoff in the benchmark.
Native time reversal recovers positions, velocities and cell entries
within `2e-13`; halving the timestep reduces extended-energy error by
approximately four. LAMMPS trajectory differences decrease with timestep.
These numerical differences are recorded rather than hidden by a loose
claim of identical trajectories.

## State, restart and scope

`Frame.settings.cell` is an immutable snapshot of the complete cell;
`settings.box` retains its three lengths for volume and density output.
`Frame.npt_rates` contains eight values in this order: particle thermostat,
x, y, z, xy, xz, yz pistons, piston thermostat. The six piston components
use the native pressure/virial order, not LAMMPS's internal Voigt order.
Version 19 checkpoints retain these rates, the complete cell and chain
state. Checkpoint restart and protocol transitions are exact, including
temperature/pressure ramps. Earlier point and sphere archives remain readable.

Native pair, bonded, material and electrostatic force terms work with
the changing cell. This path uses the native general-cell force kernels;
their current neighbor search is all-pairs. Pair cutoffs are checked
against the evolving perpendicular face heights. Dumps preserve tilts.
Callback potentials still receive positions and the three diagonal
lengths, so any shear dependence must be handled by the caller.

`shear_axes` selects any subset of the shear generators while retaining
all three normal pistons. [Selection, affine motion and validation](selective-shear.md).

The mode keeps the unreduced cell (`flip no` in LAMMPS). Very large tilts
can increase neighbor-search cost. Nonzero external shear/deviatoric loading
is available in [StressNPT](stress-control.md). Selected fixed axes,
partial coupling, dilation groups and constrained NPT remain separate
extensions. `iso` and `aniso` retain their existing
orthorhombic behavior.

## Validation and references

The [benchmark](../benchmarks/triclinic_pressure.py) compares constant,
chained and ramped 64-particle LJ runs, timestep refinement, and a
256-atom ADP nickel run against LAMMPS 22 Jul 2025 Update 4. It checks
all cell components, particle trajectories, energy and completed-velocity
pressure, as well as forces and pressure evaluated on identical states.
[Measurements and reproduction](../benchmarks/results/triclinic-pressure/README.md)

An independent ideal-gas calculation verifies initial shear acceleration
`G_ab_dot = sum_i(m_i*v_ia*v_ib)/W`. Tests also cover time reversal,
second-order energy convergence, malformed archives, CLI continuation,
initially zero tilts and NPT-to-NVE protocol boundaries.

The [manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst)
and [`fix_nh.cpp`](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/fix_nh.cpp)
were consulted at revision `06428256f980b63d014d81b9ad973a6141976a1b`.
