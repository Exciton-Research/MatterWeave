# Meltable wormlike-chain validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-MOLECULE enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.meltable_angles --lmp /path/to/lmp \
  --out /tmp/meltable-angle-results
```

[Results](results.json) retain 24 source controls, 132 source frames and 21
exact native continuations. Portable source decks, molecular coefficients,
data and dumps are retained. Dynamic cases additionally retain thermo JSON
and native midpoint checkpoints. Two numerical audits retain complete
unchanged source output separately from the matched controls.

Nine dynamics cases cover positive/negative melting energy and equal
stiffnesses under NVE/NVT/NPT. Fifteen static scans include both collinear
endpoints and the transition region. Twelve further native ensembles cover
point/sphere/body dynamics and NVE/NVT/NPT/Langevin. All 21 dynamic cases
continue bitwise.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 2.67e-15 |
| Velocity | 5.21e-17 |
| Force | 8.89e-15 |
| Energy | 6.22e-15 |
| Kinetic energy | 9.11e-18 |
| Pressure component | 5.21e-18 |
| Cell vector | 0 |

Twenty-five independent 90-digit normalized partition sums agree within
`2.68e-16` scaled error, including reference temperatures `.01` and melting
energies `+/-1000`. Native NVE refinement ratios are `3.9994628` and
`3.9996931`. Tests add the exact cosine identity, resolved endpoint energies
below dot-product resolution, all Cartesian/nine affine work, source imports
and deleted-input protocol continuation in both JSON forms.

The underflow audit has native energy `12628.768971404617`; the negative
melting-energy overflow audit has native energy `4.942226812846963`.
Both match independent energy/work within `1.47e-16` scaled error, while
unchanged source forces are nonfinite. No parent source code is changed.
[Equations and numerical conventions](../../../docs/meltable-angles.md).
