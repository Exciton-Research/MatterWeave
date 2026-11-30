# MDR nonlocal plastic contacts

Reproduce from the MatterWeave repository with NumPy and the unmodified
LAMMPS executable built from revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), with GRANULAR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.mdr --lmp /path/to/lmp --out /tmp/mdr-results
```

[Results](results.json) contain twenty-one source controls, 8,121 source
frames and forty-eight exact checkpoint continuations. Each control retains
its `in.run`, `spheres.data` and `spheres.dump`. Cyclic controls additionally
save a sampled native force/radius trace. All source decks use relative
data paths and can run independently from a copied directory.

Sixteen matched dynamics controls cover both MDR damping types, sliding
and Mindlin resistance, rolling and twisting, elastic/plastic loading,
adhesion, unequal particle sizes, third-particle screening, secondary
contacts caused by radius growth, bulk response and six confining walls.
Maximum observed absolute differences are:

| Observable | Maximum difference |
| --- | ---: |
| Position | 1.34e-15 |
| Velocity | 3.00e-14 |
| Force | 3.85e-12 |
| Angular velocity | 2.39e-13 |
| Torque | 4.76e-13 |
| Radius | 1.12e-16 |
| Pressure component | 7.53e-15 |
| Any of eighteen particle properties | 3.68e-12 |

Five prescribed loading/unloading cycles compare elastic/plastic pairs
with and without adhesion, plus an adhesive plane. Their maximum force
difference is `3.49e-9`; the maximum particle-property difference is
`8.59e-9`. Adhesive native evaluation brackets the stable contact root;
the source uses Newton iteration. These controls include tensile forces,
shrinking bridges, detachment, residual deformation and retained contacts.

Independent integration of the elastic foundation agrees with the
integrated native normal force within `1.68e-10`. For identical elastic
spheres an independent work primitive gives maximum integration errors
`3.13763e-6`, `7.84383e-7` and `1.96098e-7` as the timestep halves from
`.001` to `.00025`, with ratios `4.00012` and `3.99997`. This energy
diagnostic applies to the elastic limit; MDR reports zero potential
energy, matching the source convention for general plastic contacts.

The sixteen source-matched dynamics runs each save and exactly continue
their state. Thirty-two additional checkpoints cover both damping types,
both sliding laws, NVE, NVT, rotational Langevin and NPT, at two phases.
Continuation checks positions, velocities, forces, current radii, spin,
torques, pressure, cell and every particle/contact/wall history value.

The [feature documentation](../../../docs/mdr.md) records material bounds,
wall restrictions, state layout, small-overlap evaluation and source
references. These are implementation comparisons for the stated inputs;
they do not validate a material parameter fit.
