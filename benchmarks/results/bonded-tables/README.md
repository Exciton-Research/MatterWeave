# Bond and angle table validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.bonded_tables --lmp /path/to/lmp --out /tmp/bonded-table-results
```

[Results](results.json) retain 70 matched source controls, 358 frames and
48 exact native continuations. Each case retains its portable data/table
files, source deck, raw thermo JSON, dump and energy-offset diagnostics.
Dynamic cases retain midpoint checkpoints. Nine additional source decks
audit independent energy/force interpolation and small-sine behavior.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.45e-15 |
| Force | 2.23e-15 |
| Conservative potential energy | 8.89e-16 |
| Pressure tensor | 3.26e-18 |

Energy differences subtract the independently reconstructed source-energy
offset. Source raw energies are verified separately against a dense
70-digit spline solve to `8.9e-16`. The maximum raw offset is `.106306`.
No force, position or pressure correction is applied.

Both bond and angle tables use linear/spline interpolation and runtime
resolutions 5/11 with five nonuniform input knots, explicit/default force
derivatives, scans, NVE/NVT/NPT and wound molecular paths. Twenty-four
additional point/sphere/body ensembles include Langevin. NVE drift ratios
approach four for both models. Independent high-precision spline solutions
and exact Simpson integration of cubic forces check 136 coordinates;
quartic analytic energy and its derivatives provide an additional oracle.

The independent-interpolation audit gives bond work `-.25764` versus raw
source negative energy derivative `-.36776384143`; native energy derivative
agrees within `9.5e-13`. Angle work `-.26201238546` versus raw source
`-.31851045507` agrees with native energy derivative within `4.4e-12`.
The small-sine source audit gives work `.00701429696` versus native/analytic
`.70142969603`; native gradient error is `3.14e-10`. Parent sources and raw
source outputs remain unchanged. See [conventions](../../../docs/bonded-tables.md).
