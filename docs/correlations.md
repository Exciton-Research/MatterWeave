# Displacements and time correlations

`displacements`, `mean_squared_displacement`,
`non_gaussian_displacement` and `velocity_autocorrelation` compare two
states by particle ID. They use unwrapped positions and require neither a
force field nor NumPy.

```python
from matterweave import (displacements, mean_squared_displacement,
                        non_gaussian_displacement, velocity_autocorrelation)

print(displacements(current, reference).rows)
print(mean_squared_displacement(current, reference, remove_com=True))
print(non_gaussian_displacement(current, reference))
print(velocity_autocorrelation(current, reference))
```

The [example](../examples/correlations.py) evaluates a two-site analytic
case or compares native JSON coordinates:

```sh
python3 examples/correlations.py --out correlations.json
python3 examples/correlations.py --input current.json --reference initial.json
```

## Definitions and particle identity

`displacements` returns a `Displacements` object with primary ids,
vectors, magnitudes and rows=(dx,dy,dz,distance). Rows outside `ids` are
zero. Current and reference rows may have different orders: selected IDs
must exist in both states. Extra reference particles are ignored.

`mean_squared_displacement` returns four unweighted particle averages:
mean(dx^2), mean(dy^2), mean(dz^2) and mean(dr^2). Selection restricts the
averaging denominator as well as the displacement rows.
`non_gaussian_displacement` returns mean(dr^2), mean(dr^4) and
`3*mean(dr^4)/(5*mean(dr^2)^2)-1`. Equal nonzero displacement magnitudes
give the theoretical minimum -0.4. Native defines this last value as zero
for empty or exactly stationary groups. Source divides by zero for an
exactly stationary nonempty group; initial coordinate roundoff can also
produce a finite, uninformative source ratio from tiny residual moments.

`velocity_autocorrelation` returns unweighted mean(vx*vx_ref),
mean(vy*vy_ref), mean(vz*vz_ref) and their total. Negative correlations
are retained. It supplies a correlation at the chosen reference time;
time-origin averaging, normalization and diffusion-integral fitting are
separate analysis choices.

Position differences use unwrapped laboratory coordinates directly,
including periodic crossings and affine cell changes. No minimum image is
applied. `remove_com=True` subtracts the selected mass-weighted displacement
drift. For velocity correlation this optional native extension subtracts
the mass-weighted velocity center independently from both snapshots.
These corrections require unchanged selected particle masses. The final
correlation or moment average is still by particle count, matching source
MSD/VACF. Empty selections return zeros.

Reference refresh is explicit: pass an updated reference snapshot, or
capture a new tracker. There is no automatic dump-frequency-dependent
reference reset or implicit matching by row number.

## Persistent running references

`DisplacementTracker` stores selected IDs, masses and reference positions.
`sample` returns a new immutable tracker and a four-component MSD vector:

```python
import json
from matterweave import DisplacementTracker

tracker = DisplacementTracker.capture(initial, remove_com=True, average=True)
tracker, msd = tracker.sample(current)
saved = json.dumps(tracker.to_dict())
restored = DisplacementTracker.from_dict(json.loads(saved))
restored, next_msd = restored.sample(next_state)
```

By default average=False measures against the capture position. With
average=True, the reference is the arithmetic mean of positions at every
sample call, including the current call. Capture is not itself a sample.
The first sample therefore returns zero. Changing the sampling frequency
changes this running reference. With drift removal, each sampled
configuration is centered before averaging.

The selected population is fixed. Missing tracked IDs or changed masses
fail clearly; extra current particles do not enter the group. The saved
dictionary contains ids, masses, positions, remove_com, average and samples.
It retains the complete sample count and floating-point reference values.
Save this analysis dictionary alongside a trajectory checkpoint when its
sampling history must continue. A trajectory checkpoint alone does not
contain external analysis references.

## Source differences in running averages

The pinned source implementation differs from its running-average manual:

- Its update increments the call count before weighting the old reference,
  counting the constructor's initial reference as an additional sample.
  Ordinary orthogonal source averages can be reproduced by deliberately
  seeding native tracker samples=1 before its first call. The native
  default follows the documented average over sample calls.
- The triclinic branch updates the y and z references using the newly
  updated x reference and the current x coordinate. It can report a large
  nonzero averaged MSD even in the initial frame. Native updates all
  three coordinates independently. A separate recurrence in the benchmark
  predicts the original source output, preserving this discrepancy as an
  audit rather than comparing it to the documented native average.
- Source restart preserves the averaged positions but loses their sample
  count. Native's explicit saved tracker retains both, so continuation is
  exact.

The source sibling MSD/chunk computes a different group-center measure
without this running-average option. No accelerated variant of this base
running-average implementation is present in the pinned source.

## Units and limits

Displacements and magnitudes carry length units. MSD has squared length
units; the fourth moment has fourth-power length units. The non-Gaussian
parameter is dimensionless; VACF has squared velocity units. Scaled moments
and velocity products avoid unnecessary overflow, and the non-Gaussian
ratio is formed before restoring length units. Tests include displacement
length scales 1e-70 and 1e70 and opposite velocity scales 1e-200 and 1e200.

Default max_atoms=1000000 bounds each selected snapshot group and tracker
capture. Invalid groups, boolean flags, missing reference IDs and
unrepresentable results fail clearly. Tracker sample counts are integers
from zero through 2^63-1; a further sample beyond that limit fails.
Small resolved coordinate differences are necessarily limited by the
precision of the input positions, especially on large translations.

## References and validation

Conventions were checked against the pinned manuals for
[displacements](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_displace_atom.rst),
[MSD](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_msd.rst),
[non-Gaussian moments](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_msd_nongauss.rst)
and [VACF](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/doc/src/compute_vacf.rst),
plus their implementations in
[compute_displace_atom.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_displace_atom.cpp),
[compute_msd.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_msd.cpp),
[compute_msd_nongauss.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/EXTRA-COMPUTE/compute_msd_nongauss.cpp)
and [compute_vacf.cpp](https://github.com/lammps/lammps/blob/06428256f980b63d014d81b9ad973a6141976a1b/src/compute_vacf.cpp).

The [benchmark](../benchmarks/correlations.py) stores full source trajectory
dumps, measured columns, independent running-reference predictions and
[results](../benchmarks/results/correlations/results.json):

```sh
PYTHONPATH=. python3 -m benchmarks.correlations --lmp /path/to/lmp \
  --out benchmarks/results/correlations
```

Matched displacement/MSD/non-Gaussian/VACF controls evaluate actual source
NVE/NVT/NPT snapshots in orthogonal, skew and explicitly unwrapped cells,
with groups and drift removal. Running-average and zero-origin differences
are recorded separately. Independent 100-digit moments check the native
definitions. Tests cover row permutations, unit changes, correlation sign,
fixed-group validation, running averages and JSON reference continuation.
Native point, sphere and body trajectories in four baths reproduce all
observables and the saved running references exactly after restart.
