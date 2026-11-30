# Elastic-plastic-adhesive source controls

Reproduce from the package root with NumPy and serial LAMMPS including
GRANULAR, revision `06428256f980b63d014d81b9ad973a6141976a1b`:

```bash
python benchmarks/plastic_contacts.py --lmp /path/to/lmp --out /tmp/mw-plastic
```

`results.json` records 30 source controls (4270 frames), two imposed
plastic loading/unloading cycles (1602 frames), independent restitution
refinements and 38 exact continuations. Source directories retain input
data, scripts and complete dumps; NPZ files embed normal and rotational
contact history and integration state.

The controls cover linear/nonlinear EPA, both tangential models, four
damping choices, sliding/rolling/twisting, complete adhesive impacts and
all six plane orientations. Positions agree exactly here. Maximum
force/torque differences are `2.67e-15` / `2.78e-16`; maximum pressure
difference is `5.21e-18`. Native includes a branch-energy diagnostic;
source pair energy is zero and is not compared as stored energy.

Cyclic source forces agree within `5.33e-15`. Source integrated plastic
work agrees with independent branch integrals within `5.56e-16` for
linear EPA and `7.23e-7` for nonlinear EPA. Refining independent
frictionless collisions reaches analytic restitution errors `2.38e-7`
and `9.76e-9`. These laws dissipate energy through plastic memory even
when dashpots and friction are disabled.

Native uses the magnitude of critical friction loading where source EPA
can return a negative slider limit on tensile unloading. Source controls
therefore compare frictional compression and full frictionless normal
impacts; native tensile friction direction is separately tested. The
nonlinear source contact radius includes the factor of two absent from
the manual's radius statement. Initial zero-time force measurement does
not advance maximum overlap, and complete separation clears memory.

[Equations, source conventions and scope](../../../docs/plastic-contacts.md)
