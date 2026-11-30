# Brownian body validation archive

Source revision: 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026).
[Equations, diagnostic conventions and scope](../../../docs/brownian-body.md).
Use an unchanged CMake reference with BROWNIAN, ASPHERE and DIPOLE:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.brownian_body \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 192 matched source trajectories and
1728 frames. Cases span bodies/spherical bodies/mixed finite selections,
electric fields or active propulsion/alignment, orthogonal/skew cells,
isotropic/anisotropic friction, planar/full rotation, two timesteps and
groups. Source/noise is explicitly disabled with positive temperatures.
Positions, drift velocities, forces, torques, quaternions, auxiliary angular
momenta, potential energy and full pressure are compared. Unrepresented
source point quaternions are excluded; native point poses remain preserved.
All source decks, screens, raw owner traces, native observations, embedded
native JSON and full physical/random checkpoints remain available.
Observed maximum errors are:

- max_position: 8.8817841970012523e-16
- max_velocity: 8.3266726846886741e-17
- max_force: 6.9388939039072284e-18
- max_torque: 2.0816681711721685e-17
- max_quaternion: 3.3306690738754696e-16
- max_auxiliary_momentum: 0
- max_energy: 1.1102230246251565e-16
- max_pressure: 1.0842021724855044e-19

Forty-eight independent controls include 36 complete 100-digit body-frame
force/torque/noise/quaternion recurrences and 12 closed constant-axis
normalized-Euler rotations. Their measured maxima are:

- max_position: 8.8817841970012523e-16
- max_scaled_velocity: 1.5432100042289676e-14
- max_quaternion: 1.1102230246251565e-16

Eight source/native diffusion controls each evolve 512 bodies for 64 steps.
They check uniform/Gaussian noise, two rotational frictions and planar/full
rotation, with free center diffusion D_t=T/gamma_t and director correlations
exp(-D_r*t) or exp(-2*D_r*t). The mean comparison uses six continuum standard
errors plus the projection scheme's stated bias bound 5*D_r^2*t*dt. For a
single step, q normalization gives a correlation correction bounded by its
fourth increment moment; accumulating this bound over steps gives the
reported bias allowance. Source/native random generators intentionally
differ. Each implementation uses its fixed numerical seed across parameter
controls; these are not independent seed ensembles. Raw covariance,
correlation, continuum expectation, standard error and bias are retained.

Another 32 native controls (418 frames) cover three force families across
body/spherical/mixed-point states and all three noise modes, three dynamic-
charge/recenter combinations, and deleted-input carried/reseeded protocols.
Three range controls cover huge quaternion increments, an empty selection
and fully frozen directions. All 235 complete physical/random checkpoint
tails are exact, including orientation, auxiliary momentum, cached forces/
torques, energies, pressure, charge and full Gaussian/random state.

The first source suite exposed a one-ULP restart-frame kinetic difference
from mixed Python/NumPy scalar types. The new body path now canonicalizes
its input scalar types; the focused regression checks the actual failing
partial-group/active case. Earlier raw evidence remains in sibling
brownian-body-before-scalar-canonicalization and the diagnostic log remains
in build/brownian-body-continuation-diagnosis.log. No tolerances were added
to exact continuation checks. Both point/body configuration dataclasses
also support parameter replacement without exposing callback fields.
No parent LAMMPS source was modified.

Final validation: all 2006 source tests passed in 370.123 seconds and all
2006 installed-wheel tests passed in 370.046 seconds. The standard-library
run passed in 69.520 seconds with 590 NumPy-dependent skips. All 39 focused
tests, 11 historical checkpoint checks, automatic/explicit/installed CLI
byte comparisons, exact random restart, scoped style checks and repository
whitespace checks passed. See validation.json and cli/verification.json.
