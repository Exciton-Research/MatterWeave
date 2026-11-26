# Native long-range charge/dipole validation

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m benchmarks.dipole_ewald --lmp /path/to/lmp \
  --out /tmp/dipole-ewald
python3 -m unittest tests.test_dipole_ewald -v
```

The reference is serial LAMMPS 13 Nov 2026 at revision
`06428256f980b63d014d81b9ad973a6141976a1b`, built with DIPOLE/KSPACE.
The native implementation uses no reference executable at runtime.
[results.json](results.json) records thirteen 27-body comparisons: mixed
charges/moments in a triclinic cell, pure dipoles, charge-only particles,
dielectric scaling, a charged background, triaxial bodies, a separately
composed charge solver, and NVE/NVT/isotropic-NPT trajectories at two
timesteps. All six trajectories continue exactly from checkpoints.

| Same-state observable | Maximum absolute difference, reduced units |
| --- | ---: |
| Potential energy | 2.46e-8 |
| Cartesian force | 6.63e-10 |
| Body torque | 9.75e-10 |
| Consistently corrected pressure tensor | 6.61e-12 |

These force differences include the reference pair's approximate erfc;
the native real-space kernels use `math.erfc`. The native reciprocal sum
uses an explicit integer cube, while the reference estimates a reciprocal
sphere from accuracy `1e-13`; both use alpha 0.6. Unit tests separately
check splitting convergence.

The independent cubic single-dipole conducting-lattice energy is
`-2*pi*|mu|^2/(3*V)`. For `mu=(.2,-.3,.4)` in a 12-cube, its value is
`-0.0003514899188044136`; the native result is
`-0.00035148991880441116`. Force and torque vanish to roundoff.

Unit tests differentiate Cartesian forces, laboratory-frame rotations and
all nine strain components, rotating general strained lattices back to a
restricted basis with QR. Other checks cover the charge-only limit,
large-charge mixed-only linearity without charge-square cancellation,
exclusion corrections beyond the damped real cutoff, periodic image
translations, time reversal, second-order physical and extended-energy
convergence, every native pressure mode, Langevin and protocol restart.

The NVE/NVT maximum moment difference falls from about `4.32e-10` to
`1.08e-10` when the timestep halves, consistent with different second-order
quaternion principal-axis and dipole-DLM rotation schemes. The reference
isotropic MTK piston correction uses full translation/rotation temperature,
while native conservative volume work uses translational kinetic energy.
The NPT cell offset is about `3.14e-7` and persists at the smaller timestep;
it is retained in the measurements, not attributed to force accuracy.

For the charged background, this source revision's `ewald/disp` subtracts
a negative background virial twice. Its raw diagonal pressure discrepancy
is `2.13053e-5`; the result records that raw value as well as a tensor with
only the known `2*E_bg/V` sign correction applied. Native background work
is independently checked against its energy derivative. This adjustment
does not alter energies, forces, torques, neutral cases or trajectories.

The five-frame native trajectories took about 1.6 s and nine-frame
trajectories about 2.9 s on this environment. These direct reciprocal
Python calculations establish implementation agreement on the stated
systems; they do not measure distributed or FFT performance or establish
material stability. [Equations, conventions and limitations](../../../docs/dipole-ewald.md).

The existing 63 archived pressure checkpoints (252 completed snapshots)
and eleven older checkpoint-format compatibility cases continue exactly.
All 371 source and installed-wheel tests pass; the minimal-dependency
suite passes with 167 array-dependent skips. Eleven archived REBO
checkpoints retain identical continuations as well.
The parent source checks pass; its documentation check is blocked by the
absence of Doxygen.
