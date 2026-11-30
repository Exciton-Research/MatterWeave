# Dipole angle validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), DIPOLE,
MOLECULE and ASPHERE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.dipole_angles --lmp /path/to/lmp --out /tmp/dipole-angle-results
```

[Results](results.json) retain 45 source controls, 331 frames and 29 exact
native continuations. Each source case retains its data, deck, dump, raw
thermo and independent virial corrections. Dynamic cases retain midpoint
checkpoints. Two additional collinear source decks audit omitted energy.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 6.61e-12 |
| Force | 5.39e-11 |
| Dipole vector | 4.47e-11 |
| Torque | 6.39e-11 |
| Potential energy | 3.53e-12 |
| Pressure after virial correction | 5.93e-14 |
| Cell vector | 1.89e-11 |

Same-state force/torque/energy differences are respectively `1.0e-15`,
`1.12e-15` and `8.89e-16`. The source omits the force couple's virial;
raw pressure differs by up to `.000913`. Pressure comparisons add the
independent vector-form force moment tensor to raw source output. No
force, torque, energy or trajectory correction is applied.

Six coefficient/topology profiles cover NVE/NVT/NPT and orientation scans.
Thirty analytic vector checks independently verify energy, force, torque
and all nine virial components. Eight additional sphere/body ensembles
include Langevin and continue bitwise.

Three fixed-duration controls use timesteps `.002`, `.001`, `.0005`.
Native/source force differences decrease from `5.39e-11` to `1.35e-11`
to `3.37e-12`; the native and source DLM rotation schemes differ at second
order. Native NVE drift ratios approach four for both sphere and triaxial
body states.

At exactly parallel/antiparallel directions, source energy is zero because
the zero-force-couple branch skips its tally. Native energies
`.036794728062009924` and `1.1515254630174745` agree with the analytic
formula; torques are zero. Raw audit decks and outputs are unchanged.
See [equations and input conventions](../../../docs/dipole-angles.md).
