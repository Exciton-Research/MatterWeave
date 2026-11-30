# Force-free and limited Verlet validation

Reproduce from matterweave with NumPy and unchanged LAMMPS source:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m benchmarks.verlet_controls --lmp /path/to/lmp \
  --out /tmp/verlet-controls-reproduction
```

reference.json records the source revision, executable hash and core styles.
All source inputs, screen output, full-precision dumps, native inputs and
checkpoint records remain alongside results.json. No parent source was changed.

The 96 matched controls (864 configurations) comprise 32 force-free and 64
limited trajectories, crossing free/field/Morse/spring forces, two cells,
full/partial selections, two timesteps and two caps for the limited mode.
Every source limit count matches exactly at every snapshot. Maximum absolute
errors were 8.882e-16 position, 1.041e-17 velocity, 3.110e-16 force,
5.552e-17 potential, 1.735e-18 kinetic energy and 1.559e-19 pressure.

Twenty-four independent closed force-free controls check x=x0+n*dt*v0
under nonzero physical fields, including partial groups. Largest position/
velocity error was 5.330e-15. Twenty-four separate 100-digit clipped
kick/drift/kick recurrences check direction, displacement and the exact
number of saturated half kicks under strong fields. Largest position and
velocity errors were 2.665e-15 and 1.388e-17. These calculations do not use
the native integration or clipping helpers.

Four 500-digit range controls cover force-free motion with huge velocity
and force/mass ratio, a kick that overflows before clipping, overflowing
speed squares and an underflowing squared speed bound. They match the
independent position/velocity calculation exactly at stored precision.
Three actual source audits isolate the limited mode's failures. All source
runs exit zero here: the overflowing kick emits nonfinite motion; overflowing
speed and limit squares make inf>inf false and allow displacement 1 rather
than .1; a squared bound underflows to zero and incorrectly stops velocity.
Native retains finite .1 displacement for the two large cases and positive
1e-200 displacement/velocity for the tiny-bound case. These range audits
are separate from matched trajectories.

Twelve native controls (168 frames) cover particle springs, velocity drag,
active driving, dynamic charges with recentering, and deleted-input protocols
that carry histories or leave/re-enter the algorithms. Limit and timestep
changes preserve a continued segment's counter. Two separate matched
source/native timestep protocols cross five fine and seven coarse steps.
Positions, velocities and forces agree exactly in both modes. Source resets
its counter at each run initialization, while native continues its segment;
source_counts_with_run_reset_offsets records the explicit translation. The
continued limited counts are 0,4,6,8,10,12,12,18,22,26,30,34,38,42.

All 123 complete physical/count checkpoint continuations are exact, including
cached velocity-dependent forces, charges and protocol progress. Eight of
these checkpoints cover interiors and both duplicate boundary frames in the
two source-matched protocols. The initial frame captures owner count and
zero event history. The counter records actual half-kick reset operations;
hard cutoff classifications can depend on rounding at the boundary.

CLI checks compare automatic NumPy selection, explicit NumPy and an installed
wheel for both modes: CSV and extended XYZ bytes agree exactly. Saving at
step 13 and continuing to step 16 reproduces full physical state, forces,
pressure and counter phase exactly. Final limit counts are zero for force-free
and 65 for the limited example. See cli-force_free/verification.json,
cli-displacement_limited/verification.json and validation.json for CLI and
package-wide results.

All 2129 source tests passed in 537.953 seconds and all 2129 installed-wheel
tests passed in 587.200 seconds. The standard-library suite passed in
170.176 seconds with 669 NumPy-dependent skips. All 123 focused tests, eleven
historical checkpoint cases, examples, scoped style and parent repository
whitespace checks passed.
