# Point Brownian validation archive

Source revision: 06428256f980b63d014d81b9ad973a6141976a1b (13 Nov 2026).
[Equations, phase and diagnostic conventions](../../../docs/brownian.md).
Use an unchanged CMake reference with BROWNIAN and the active-force controls:

```sh
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -m benchmarks.brownian \
  --lmp /path/to/unchanged/lmp --out /new/output/directory
```

[results.json](results.json) records 144 matched deterministic source controls
and 1296 frames: three force families (Morse, individual springs plus uniform
force, velocity-active plus uniform force), selected/all owners, two mass
scales, three friction coefficients, two timesteps and orthogonal/skew cells.
Noise is explicitly disabled with positive source/native temperature. Source
pe, force, drift velocity, position and the complete pressure tensor are
compared. Every input, screen, raw owner dump, native observation, embedded
native JSON and complete random/physical checkpoint remains available.
Observed maxima are:

- max_position: 2.2204460492503131e-16
- max_drift_velocity: 1.609823385706477e-15
- max_force: 1.5959455978986625e-16
- max_energy: 2.7755575615628914e-17
- max_pressure: 8.3266726846886741e-17

Forty-eight independent controls include 24 100-digit harmonic Euler
solutions and 24 independently generated literal seeded uniform/Gaussian
sequences evaluated at 100-digit precision. The maximum position or scaled
velocity error is 1.4918621893400541e-15.

Eight source/native free-diffusion controls each evolve 2048 owners for
32 steps, spanning both distributions, two temperatures and two frictions.
Mean, mean-square displacement and cross covariance are compared with the
closed D=T/gamma law, including the uniform sum's finite-step fourth moment.
The predefined bound is six standard errors; the largest observed value
across both implementations is 2.2227854153031164. These use the same numerical seed within an
implementation while changing the physical scale; they are scaling controls,
not eight independent seed realizations. Source uses Marsaglia and native
uses Python Random, so individual stochastic paths are not compared.
Each native diffusion trajectory has an exact random/physical checkpoint.

Eight further native controls (106 frames) check selected/frozen axes,
three charge/noise combinations and deleted-input protocols that either
continue a seed or explicitly change it. Each protocol also matches an
explicit standalone integration with the prescribed carried/reseeded phase.
Four separate range controls retain finite drift with tiny friction and
subnormal coordinate increments, or leave empty/frozen noise inactive.
All 164 native checkpoints are exact, including full generator state,
Gaussian cache, step count, parameters, physical forces, pressure and charges.
No callback object or original input file is needed on restart.

The earlier successful suite before the inactive-noise guard remains in
../brownian-before-inactive-noise-guard; it is not double-counted. Initial
focused probes and their original failures remain in build/brownian-*.log.
No parent LAMMPS source was modified. Source restart does not save Brownian
noise state; native random continuation is an additional capability.

Final regression validation: all 1992 tests pass from source (457.945 s)
and the installed wheel (463.330 s). The standard-library run passes all
1992 tests with 579 array-dependent skips (67.405 s). All 37 focused tests,
11 historical checkpoints, scoped style and global whitespace checks pass.
[CLI evidence](cli/verification.json) records identical automatic-backend,
explicit NumPy and installed-wheel bytes, plus automatic random continuation
from step 13 through 16 without callback reconstruction.
