# Constant-force group-pulling validation

Reproduce with NumPy and the unchanged EXTRA-FIX executable:

```sh
python3 -m benchmarks.group_pull --lmp build/reference-extra/lmp \
  --out /tmp/group-pull-reproduction
```

[results.json](results.json) records the source revision and executable hash.
The 324 matched source controls cover tether, automatic radial coupling and
fixed-direction coupling; three active-axis sets; attractive/repulsive
forces; point, sphere and body particles; orthogonal, tilted and multiply
unwrapped coordinates; and static/dynamic observations. They contain 1,620
actual source frames. Maximum differences are 2.23e-16 for total transfer,
1.67e-16 for individual forces, 6.94e-18 for velocities and 2.85e-14 for
unwrapped positions. Source inputs, screens, dumps and native observations
are retained for every control.

Forty-eight independent 100-digit energy/force evaluations and two analytic
uniform-acceleration solutions have maximum error 4.45e-16. The unit suite
also checks Cartesian force derivatives and all nine affine cell-work
derivatives, including overlapping groups and inactive force axes.

Two actual source audits separately demonstrate coincident-tether division
by zero and the small-separation automatic-coupling direction floor. The
native model uses its documented zero-force cusp and actual nonzero radial
direction. These audits do not enter the agreement gates.

Sixty-three further geometry/bath/protocol controls exercise the three pull
modes. Together with dynamic source controls they provide 252 exact full
physical checkpoint continuations, including all kinetic and rotational
energies, forces, orientations, cell, pressure, bath and protocol phase.
Original protocol inputs are unavailable during continuation.

Source and installed wheel each pass all 2,290 tests. The standard-library
run passes with 735 optional-dependency skips. Five older group-spring
checkpoints preserve every compared field byte-for-byte, and eleven
historic checkpoints continue exactly. Point/body CLI snapshots match
per backend, including deleted-input continuation and current YAML geometry.
All 293 Python modules in the wheel match source and installation exactly.
Hashes and final checks are recorded in [validation.json](validation.json).
