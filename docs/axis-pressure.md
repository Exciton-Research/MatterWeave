# Selected-axis and coupled pressure control

`AxisNPT` (`npt.mode="axes"`) controls any nonempty selection of
orthorhombic box lengths under one scalar pressure target. A coupling
option makes selected lengths change by the same fractional amount,
preserving their ratios. Other box lengths stay fixed; particles still
move in all three Cartesian directions.

```python
from matterweave import AxisNPT, Cell
from matterweave.array_md import periodic_md

bath = AxisNPT(temperature=.5, pressure=.01, tdamp=.2, pdamp=1.,
               axes=("x","y"), couple="xy")
frames = periodic_md(positions, velocities,
    Cell((8.,8.,4.), periodic=(True,True,False)),
    potentials=potentials, npt=bath, dt=.0002, steps=1000)
```

```json
"npt": {"mode":"axes", "temperature":0.5, "pressure":0.01,
        "tdamp":0.2, "pdamp":1.0, "axes":["x","y"], "couple":"xy"}
```

`axes` defaults to `("x","y","z")`, `couple` to `"none"`.
Valid coupling choices are none, xy, xz, yz and xyz; every coupled axis
must be selected. Axes are stored in canonical x/y/z order. All 14 valid
selection/coupling combinations are supported. Each controlled direction
must be periodic. Inactive directions can be periodic or open, including
an open width smaller than twice the pair cutoff. The cutoff must still
fit within half **every periodic** face spacing.

Temperature is in energy units, pressure in energy per volume and damping
times in native time units. Particle count, masses and unit conversion
follow the ordinary engine APIs. Final temperature/pressure, ramp steps,
thermostat chain lengths and subloops use the same conventions as
[anisotropic NPT](anisotropic-pressure.md). This integration requires NumPy.

## Piston equations and work

Each active length has a logarithmic rate `g_a`. A coupled group uses
one shared rate and the mean of its kinetic-plus-configurational pressure
components. Inactive rates are exactly zero. With
`W=(N+1)*T_initial*pdamp^2`, `K_a=sum_i m_i*v_ia^2` and virial `W_aa`,

```text
g_dot_group = [mean_group(K_a+W_aa) - P_target*V + C] / W
C = (K_x+K_y+K_z)/(3*N), if mtk=True; otherwise zero
v_dot_ia contains -[g_a + trace(g)/(3*N)]*v_ia, if mtk=True
v_dot_ia contains -g_a*v_ia, if mtk=False
```

Position/cell dilation and velocity scaling use the existing symmetric
splitting about the origin. Coupled axes contribute separately to the
piston kinetic moment `W*sum(g_a^2)`. Its thermostat target is
`n_active*T`, except full xyz coupling uses `T`, following the reference
piston-thermostat convention. Thermostat masses, chains and ramp behavior
are the same as in the existing pressure modes.

The constant-target extended energy contains physical energy, `P*V`,
active piston kinetic energies and the particle/piston thermostat
energies. Ramps report no conserved extended energy. The common `3*N`
MTK denominator and **total translational** kinetic numerator preserve
continuous work balance for arbitrary axis selections: the piston term
`trace(g)*sum(K_a)/(3*N)` cancels the global MTK velocity work. This is
also the convention used by the existing full-axis native integrators.

For spheres and ellipsoids the particle bath includes translational and
rotational energy, while the piston and its MTK work use center motion.
Coupling changes cell lengths and centers, retaining the ordinary body
rotation, torques and contact-history integration.

## Reference comparison and continuation

LAMMPS `fix nh` instead uses selected diagonal kinetic components divided
by `n_active*N` for its partial-axis MTK piston term, and rate trace
with that same denominator for velocity scaling. Thus partial-axis MTK
trajectories differ from the native conservative work convention. This
is documented behavior, not a claim of an identical source trajectory.
With `mtk=False`, or with all three axes selected, equations agree with
the reference and the benchmark checks matching trajectories. Source
values and raw differences for partial-axis MTK remain in the results.

`AxisNPT` with all axes and no coupling reproduces native
`AnisotropicNPT` exactly. Full xyz coupling has the isotropic normal
pressure law, while retaining the five-value axis-rate representation.
`Frame.npt_rates` stores particle bath, x/y/z pistons and piston bath.
Inactive rates must be zero and coupled rates identical; invalid saved
rates are rejected. Settings, ramps and chain state survive checkpoints
and protocol transitions. Existing checkpoint layouts retain their
normal particle-kind records, with `npt.mode="axes"` identifying the
new settings. Older formats continue to load unchanged.

Partly periodic cells retain their complete periodic mask and current
lengths in every frame. Lengths are normalized consistently on initial
input and dilation so NumPy-backed inputs and JSON-restored cells follow
the same arithmetic on restart.

This mode controls orthorhombic normal lengths with a common pressure
and damping time by default. [Individual axis controls](axis-controls.md)
add separate normal targets, ramps, damping and reference-cell work.
It does not add selective tilt pistons, dilation groups, arbitrary fixed
points or RATTLE under pressure control. Use the existing triclinic and
stress modes for their documented full-cell controls. These remain
three-dimensional particle simulations, including when one length is fixed.

## Validation and references

The benchmark runs all 14 choices with MTK off/on, plus two partly periodic
cases with thermostat chains and subloops. All 30 trajectories restart
exactly. Twenty-one cases have matched source equations; the other nine
retain their raw MTK-convention differences. Independent analytic piston
kicks/scales and extended-energy timestep convergence check the native
work law. The error decreases by approximately four when the timestep is
halved. Tests additionally check fixed lengths, coupled ratios, all chains,
open-width handling, sphere/ellipsoid continuation, protocol changes and
ramps. All 63 archived pressure checkpoints retain identical continuations.
[Measurements and reproduction](../benchmarks/results/axis-pressure/README.md).

Both `doc/src/fix_nh.rst` and `src/fix_nh.cpp` (coupling, piston updates,
thermostat moments, velocity scaling and external work), plus the sphere
and asphere integration conventions already documented in their native
features, were consulted at revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026).
The manual cites Martyna, Tobias and Klein, J. Chem. Phys. 101, 4177
(1994), and Tuckerman et al., J. Phys. A: Math. Gen. 39, 5629 (2006).
[Reference manual](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/fix_nh.rst).
