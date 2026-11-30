# Group dipole validation archive

Reproduce with NumPy and serial LAMMPS containing DIPOLE, MOLECULE,
EXTRA-COMPUTE and EXTRA-PAIR:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.dipole_analysis \
  --lmp /path/to/lmp --out benchmarks/results/dipole-analysis
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/dipole-analysis.md).

[results.json](results.json) retains 240 matched controls, 480 static source
frames, three separate source audits, 84 independent checks and twelve
exact native continuations. Static inputs run one step without integration.
Raw data, input decks, screen output, source magnitudes/vectors and native
group metadata are retained. The largest matched error divided by
max(1,abs(native)) is 3.109e-15. The largest absolute discrepancy from
100-digit literal moments is 8.89e-16.

Controls cover neutral, charged and zero-charge groups, mass and geometric
center corrections, laboratory and rotated body moments, partial/single/
empty groups, skew and unwrapped cells. TIP4P controls include selecting
oxygen without either hydrogen, so the atomic correction center and
charge-site displacement remain independently observable.

Separate source audits retain loss of the squared-norm magnitude at
component scales 1e-200 and 1e200, plus a 0.00260417 charge-moment error
after a common translation of 2**45. Native uses hypot and relative
coordinates, agreeing with the latter's stored-coordinate 100-digit
moment within 5.56e-17. Source sorting is disabled in all static controls;
debug-screen.txt in the translation folder retains the earlier source
spatial-sort failure with its default setting. This unrelated failure is
excluded from dipole comparison statistics.

Independent checks evaluate random charged-group moments in 100-digit
arithmetic and closed charge separations with reciprocal charge/length
scales from 1e-200 through 1e200. Twelve point/sphere/body trajectories in
NVE, NVT, NPT and Langevin reproduce both correction centers, selected
groups, vectors, magnitudes and rotating permanent moments exactly after
midpoint continuation.
