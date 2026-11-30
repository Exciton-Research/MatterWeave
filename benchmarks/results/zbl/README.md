# Switched ZBL validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), plus
MOLECULE for the molecular-weight audit:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.zbl --lmp /path/to/lmp \
  --out /tmp/zbl-results
```

[Results](results.json) retain 41 source controls, 545 source frames and
54 exact continuations. Directories contain portable `in.run`, complete
particle/coefficient data and dumps; dynamics directories also include
thermodynamic JSON and native midpoint checkpoints. No source code is changed.

Twenty-seven trajectories compare uniform, mixed and explicitly overridden
cross nuclei, three inner radii and NVE/NVT/NPT. Three further trajectories
cross the outer cutoff. A primitive cell is compared with 64 source particles.
Source and native consume unchanged coefficient rows with explicit overrides.

| Main trajectory observable | Maximum absolute difference |
| --- | ---: |
| Position | 4.45e-15 |
| Velocity | 1.95e-16 |
| Force | 3.00e-14 |
| Potential energy | 6.67e-15 |
| Kinetic energy | 3.82e-17 |
| Pressure component | 3.47e-17 |
| Cell vector | 0 |

Thirty independent 100-digit switched energy/force calculations agree
within `3.58e-14` relative. Drift refinement ratios range from `4.000008`
to `4.000056`. All 30 source trajectories and 24 additional native
point/sphere/ellipsoid bath controls continue exactly.

Nine cutoff controls retain both raw source residuals and independent
values. Native relative error is at most `6.67e-16`. At the floating-point
distance immediately below three, source energy/force are both
`-3.469446951953614e-18`; independent and native energy are approximately
`2.2718816625116e-48`, with force `1.5347468113076e-32`. Native uses a local
series to preserve this limit. Narrow switching and nano-unit controls
are retained separately; their large physical force scales are not
included in the main reduced-unit table above.

The molecular audit confirms that source retained pairs ignore fractional
weights: at weight `.2`, source energy `.5355901993570423` equals native
unweighted energy, while native weighted energy is `.10711803987140847`.
This native weight extension is documented explicitly. Source dynamics
controls use unit weights throughout.

[Equations, units, mixing, weight conventions and scope](../../../docs/zbl.md).
