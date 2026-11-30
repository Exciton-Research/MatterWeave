# Cosine adhesion and WCA validation

Reproduce with NumPy and LAMMPS revision
`06428256f980b63d014d81b9ad973a6141976a1b` (13 Nov 2026), EXTRA-PAIR enabled:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.cosine_pair --lmp /path/to/lmp \
  --out /tmp/cosine-pair-results
```

[Results](results.json) retain 53 source controls, 373 source frames and
32 exact continuations. Source folders contain portable `in.run`, complete
particle/coefficient data and dumps. Dynamic folders include thermo JSON
and native midpoint checkpoints. Source code is unchanged.

Twelve uniform trajectories cover soft, WCA-tail, pure-WCA and signed
strength profiles under NVE/NVT/NPT. Six typed trajectories include
ordinary/fractional molecular weights. Two additional trajectories cross
cutoff inward/outward. Thirty static controls include coincident soft
particles, minimum and cutoff boundaries, adjacent representable distances
and negative strength. Three primitive image controls use 64 source atoms.

| Observable | Maximum absolute difference |
| --- | ---: |
| Position | 3.56e-15 |
| Velocity | 6.91e-16 |
| Force | 2.99e-13 |
| Energy | 4.67e-14 |
| Kinetic energy | 1.06e-16 |
| Pressure component | 2.23e-15 |
| Cell vector | 0 |

Twenty independent analytic profile checks agree within `6.42e-16` scaled
error. Three 80-digit WCA endpoint checks agree within `5.56e-16` relative
error. For epsilon `.4` and sigma/cutoff `1.4`, native energy just below
cutoff is `3.62232e-31`, while source subtraction gives `-5.55112e-17`.
Raw source/native values and forces remain recorded. At cutoff both are
zero. Flat soft overlaps have finite energy and exactly zero force.

NVE refinement ratios are `4.0001787` and `4.0000449`. All 20 source
trajectories and 12 native point/sphere/body controls continue exactly,
preserving rotations under four baths. Tests cover Cartesian/nine affine
work, explicit cross rows, domains, source flags/fallbacks and protocols
after deleting original files.

[Equations, WCA-only offset and numerical conventions](../../../docs/cosine-pair.md).
