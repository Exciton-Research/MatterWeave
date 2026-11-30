# Recenter validation archive

Reference revision: 06428256f980b63d014d81b9ad973a6141976a1b,
13 Nov 2026. See [phase, geometry and unit conventions](../../../docs/recenter.md).

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.recenter \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 624 matched source controls and 5616
frames. Cases span point/sphere centers, mixed masses, all/half COM groups,
default/all/disjoint/empty shifted groups, box/lattice/fraction units,
active-axis masks, captured initial coordinates, orthogonal/skew cells,
image winding, two timesteps, free/spring-driven NVE, NVT and NPT-z.
The finished implementation is observed at its actual post-drift operation;
its mass center, displacement and distance are compared with every source
fix report. Physical coordinates/velocities/forces/energy/pressure are also
compared. Each matched trajectory has an exact native checkpoint tail.

Maximum coordinate/velocity/force/energy/pressure/report errors are
2.843e-14 / 1.111e-16 / 1.990e-14 / 2.693e-15 / 1.864e-20 / 1.236e-14.
Matched NVT explicitly uses 3N thermal DOF. NPT-z additionally specifies
one-element chains, fixed dilation origin zero and MTK off. Source's
partial-axis MTK correction uses pdim*N while native retains its established
3N convention. An unmatched MTK-on deck is retained, rather than weakening
its comparison tolerance.

Forty-eight independent controls include 24 100-digit mass-center/common
translation checks and 24 closed spring-force kick trajectories. The latter
verify that recenter happens before evaluating the new force and does not
replace physical velocities. Thirty-five additional native continuations
cover point/sphere/body/mixed shapes over all eight ensembles, active MDR,
dynamic charges and a deleted-input absolute-clock region protocol.
Together all 659 native continuations are exact.

Two actual source range audits remain separate. With two masses 1e308,
source's raw total/products produce NaN recenter output; native returns
a finite center and positions (-1,0,0)/(1,0,0). A finite 1e200 shift has
an infinite source squared-norm distance while native's scaled distance
is 1e200. Both unmodified source runs finish successfully and retain their
nonfinite diagnostic output. The KOKKOS source shares raw center reductions
and squared norm arithmetic; it was inspected but not executed.

Earlier unmatched setup controls remain under before-matched-thermostat-dof,
before-matched-piston-settings and before-matched-mtk-convention. Failed
huge/aspect-ratio box probes remain under before-scaled-norm-source-box and
before-finite-source-audit-box; the final norm audit uses a finite ordinary
box and a large requested target, isolating the recenter calculation.
The source logs were verified to contain all successful controls before
corrected bath, winding, independent and native records were completed.
The command above reproduces the finished suite. All source decks, screens,
data, owner dumps, native reports and checkpoints remain available.
No parent LAMMPS source was modified.

Final regression validation: 1946 tests pass from source (368.167 s) and
the independently installed wheel (362.620 s). The standard-library run
passes all 1946 tests with 561 array-dependent skips (66.904 s). All 37
focused tests, 11 historical checkpoints, scoped style and global whitespace
checks pass. [CLI evidence](cli/verification.json) records identical scalar,
array and installed-wheel output and exact continuation from step 13 to 16.
