# Group force moment validation archive

Reproduce with NumPy and serial LAMMPS containing DIPOLE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.force_moments \
  --lmp /path/to/lmp --out benchmarks/results/force-moments
```

Reference revision: `06428256f980b63d014d81b9ad973a6141976a1b`,
13 Nov 2026. See [definitions and source conventions](../../../docs/force-moments.md).

[results.json](results.json) retains 48 matched controls, 96 static source
frames, nineteen independent checks and twelve exact native continuations.
Inputs run one step without integration. Raw data, decks, screen output,
per-particle force/couple dumps and native torque decompositions remain
available. The largest matched error divided by max(1,abs(native)) is
1.333e-15, and source force/couple samples match exactly. The largest
absolute discrepancy from independent equations is 1.111e-16.

Controls prescribe four particle loads plus a uniform electric field.
They check source fcm and orbital torque group variables, separate intrinsic
couple sums, force-dot-velocity power and torque-dot-angular-velocity power.
Selected/single/empty groups, unequal masses, orthogonal/skew/unwrapped
positions and point/sphere/body/mixed observations are covered. Body source
snapshots carry the same mass, world dipole and world angular velocity in
a sphere/dipole style for these static measurements. They do not integrate
or compare ellipsoid dynamics through that representation.

Independent checks evaluate selected moments in 100-digit arithmetic,
closed force couples across reciprocal length/force scales 1e-200 to 1e200,
and rigid-motion virtual power. Unit tests also check torque-origin shifts,
boost power, rotation covariance and large common translations. The boost
identity permits three ulps for separately rounded boosted input velocities
and net-force products; literal stored-input moments are checked separately.

Twelve point/sphere/body trajectories in NVE, NVT, NPT and Langevin retain
all selected orbital/intrinsic force measurements exactly after midpoint
continuation, using the force and torque arrays actually stored in each
frame.
